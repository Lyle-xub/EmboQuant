#include "fp4/nvfp4_skinny_common.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
using bf = __nv_bfloat16;
using flash_rt::nvfp4_skinny::e2m1x4;
using flash_rt::nvfp4_skinny::mma_nvf4;
using flash_rt::nvfp4_skinny::quant_block16;
using flash_rt::nvfp4_skinny::ue4m3_ceil;
using flash_rt::nvfp4_skinny::ue4m3_value;
constexpr int kTile = 128;
constexpr int kRows = 16;

__device__ __forceinline__ void fp8_packet(const float (&v)[16], uint8_t* memory) {
    auto* out = reinterpret_cast<uint16_t*>(memory);
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        uint16_t value;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(value) : "f"(v[2*p+1]), "f"(v[2*p]));
        out[p] = value;
    }
}

template<bool FP4, bool GEGLU>
__global__ void ae_tiered_activation(const bf* x, uint8_t* packed, uint8_t* sf, float* row_scale, int k) {
    if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
    extern __shared__ float cache[];
    __shared__ float maxima[8];
    __shared__ float inv;
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const bf* src = x + size_t(row) * (GEGLU ? 2*k : k);
    float maximum = 0.f;
    for (int i = tid; i < k; i += blockDim.x) {
        float value = __bfloat162float(src[i]);
        if constexpr (GEGLU) {
            const float g = value;
            const float gelu = g / (1.f + expf(-1.5957691216057308f * g * (1.f + .044715f*g*g)));
            value = __bfloat162float(__float2bfloat16_rn(gelu * __bfloat162float(src[k+i])));
        }
        cache[i] = value;
        maximum = fmaxf(maximum, fabsf(value));
    }
    for (int delta = 16; delta; delta /= 2) maximum = fmaxf(maximum, __shfl_down_sync(0xffffffffu, maximum, delta));
    if ((tid & 31) == 0) maxima[tid / 32] = maximum;
    __syncthreads();
    if (tid == 0) {
        float peak = 0.f;
        for (int i = 0; i < 8; ++i) peak = fmaxf(peak, maxima[i]);
        const float scale = fmaxf(peak / (FP4 ? 2688.f : 448.f), 1.e-12f);
        row_scale[row] = scale;
        inv = 1.f / scale;
    }
    __syncthreads();
    for (int g = tid; g < k / 16; g += blockDim.x) {
        float v[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) v[j] = cache[g*16+j] * inv;
        const size_t index = size_t(row) * (k / 16) + g;
        if constexpr (FP4) quant_block16(v, packed + 8*index, sf + index);
        else fp8_packet(v, packed + 16*index);
    }
}

template<int Depth>
__device__ __forceinline__ void encode_weight(const uint32_t* words, const bf* scale, const bf* center,
    float inv, int col, int group, int n, int k, uint8_t* dst, uint8_t* sf) {
    constexpr bool fp4 = Depth <= 2;
    constexpr float unit = 1.f / (1 << (2 * (Depth - 1)));
    constexpr float offset = 2.f - .5f * unit;
    const int idx = group * n + col;
    const int stride = (k / 16) * n;
    uint32_t p[Depth];
    #pragma unroll
    for (int plane = 0; plane < Depth; ++plane) p[plane] = words[idx + plane*stride];
    const int qg = (group / 8) * n + col;
    const float s = __bfloat162float(scale[qg]), z = __bfloat162float(center[qg]);
    float v[16], peak = 0.f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        uint32_t q = (p[0] >> (j*2)) & 3;
        #pragma unroll
        for (int plane = 1; plane < Depth; ++plane) q = (q << 2) | ((p[plane] >> (j*2)) & 3);
        v[j] = __bfloat162float(__float2bfloat16_rn(fmaf(q*unit-offset, s, z))) * inv;
        if constexpr (fp4) peak = fmaxf(peak, fabsf(v[j]));
    }
    if constexpr (fp4) {
        const uint8_t code = ue4m3_ceil(peak / 6.f);
        *sf = code;
        const float local = ue4m3_value(code);
        const float a = local > 0.f ? 1.f / local : 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            reinterpret_cast<uint16_t*>(dst)[j] = e2m1x4(v[4*j]*a, v[4*j+1]*a, v[4*j+2]*a, v[4*j+3]*a);
    } else fp8_packet(v, dst);
}

__device__ __forceinline__ uint32_t read32(const uint8_t* data) {
    return *reinterpret_cast<const uint32_t*>(data);
}

__device__ __forceinline__ void mma_fp8(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template<int Depth, int BN, bool FusedReduce>
__global__ void ae_slice_tiered_skinny(const uint8_t* a, const uint8_t* a_sf, const float* act_scale,
    const uint32_t* words, const bf* scale, const bf* center, const float* weight_scale, bf* out,
    float* parts, int* counters, int m, int n, int k, const uint8_t* encoded, const uint8_t* encoded_sf) {
    constexpr bool fp4 = Depth <= 2;
    constexpr int bytes_per_word = fp4 ? 8 : 16;
    constexpr int pitch = 8*bytes_per_word + 16;
    constexpr int threads = BN*4;
    __shared__ __align__(16) uint8_t aw[kRows][pitch], bw[BN][pitch];
    __shared__ __align__(16) uint8_t as[kRows][8], bs[BN][8];
    __shared__ int last;
    const int n0 = blockIdx.x * BN;
    const int split = blockIdx.y, splits = gridDim.y;
    const int first = (k / kTile) * split / splits;
    const int stop = (k / kTile) * (split + 1) / splits;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const float winv = 1.f / *weight_scale;
    auto load_weights = [&](int tile) {
        for (int j = tid; j < BN * 8; j += threads) {
            const int col = j % BN, group = j / BN;
            uint8_t* dst = bw[col] + group*bytes_per_word;
            if (encoded) {
                const size_t offset = size_t(n0+col)*(k/16) + tile*8+group;
                if constexpr (fp4) {
                    *reinterpret_cast<uint2*>(dst) = reinterpret_cast<const uint2*>(encoded)[offset];
                    bs[col][group] = encoded_sf[offset];
                } else {
                    *reinterpret_cast<uint4*>(dst) = reinterpret_cast<const uint4*>(encoded)[offset];
                }
            } else {
                encode_weight<Depth>(words, scale, center, winv, n0+col, tile*8+group, n, k,
                                     dst, &bs[col][group]);
            }
        }
    };
    load_weights(first);
    cudaGridDependencySynchronize();
    float acc[4] = {};
    for (int tile = first; tile < stop; ++tile) {
        if (tile != first) load_weights(tile);
        for (int i = tid; i < kRows * 8; i += threads) {
            const int row = i / 8, group = i % 8;
            const size_t index = size_t(row) * (k / 16) + tile*8 + group;
            uint8_t* dst = aw[row] + bytes_per_word*group;
            if constexpr (fp4) {
                *reinterpret_cast<uint2*>(dst) = row < m ? *reinterpret_cast<const uint2*>(a + 8*index) : make_uint2(0,0);
                as[row][group] = row < m ? a_sf[index] : 0;
            } else {
                *reinterpret_cast<uint4*>(dst) = row < m ? *reinterpret_cast<const uint4*>(a + 16*index) : make_uint4(0,0,0,0);
            }
        }
        __syncthreads();
        constexpr int inner_k = fp4 ? 64 : 32;
        const int row_a = lane / 4, col_b = warp*8 + lane/4;
        #pragma unroll
        for (int pass = 0; pass < kTile / inner_k; ++pass) {
            const int off = pass*32 + (lane%4)*4;
            const uint32_t a0=read32(aw[row_a]+off), a1=read32(aw[row_a+8]+off);
            const uint32_t a2=read32(aw[row_a]+off+16), a3=read32(aw[row_a+8]+off+16);
            const uint32_t b0=read32(bw[col_b]+off), b1=read32(bw[col_b]+off+16);
            if constexpr (fp4) {
                const int owner = (lane&1)*8 + row_a;
                mma_nvf4(acc,a0,a1,a2,a3,b0,b1,read32(as[owner]+pass*4),read32(bs[col_b]+pass*4));
            } else mma_fp8(acc,a0,a1,a2,a3,b0,b1);
        }
        __syncthreads();
    }
    const size_t mn = size_t(m) * n;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int row = lane/4 + 8*(j/2), col = n0 + warp*8 + 2*(lane%4) + j%2;
        if (row < m) {
            const size_t pos = size_t(row)*n + col;
            if (splits == 1) out[pos] = __float2bfloat16_rn(acc[j] * (act_scale[row] * *weight_scale));
            else parts[split*mn + pos] = acc[j];
        }
    }
    if constexpr (FusedReduce) {
        if (splits > 1) {
            __threadfence();
            __syncthreads();
            if (tid == 0) last = atomicAdd(counters + blockIdx.x, 1) == splits - 1;
            __syncthreads();
            if (last) {
                for (int i = tid; i < m * BN; i += threads) {
                    const int row = i / BN;
                    const size_t pos = size_t(row)*n + n0 + i % BN;
                    float value = 0.f;
                    for (int s = 0; s < splits; ++s) value += __ldcg(parts+s*mn+pos);
                    out[pos] = __float2bfloat16_rn(value * (act_scale[row] * *weight_scale));
                }
                __syncthreads();
                if (tid == 0) atomicExch(counters + blockIdx.x, 0);
            }
        }
    }
}

__global__ void ae_tiered_reduce(const float* parts, const float* act_scale, const float* weight_scale,
                                 bf* out, int m, int n, int splits) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m * n) return;
    int mn = m*n;
    float value = 0.f;
    for (int s = 0; s < splits; ++s) value += parts[s*mn + i];
    out[i] = __float2bfloat16_rn(value * (act_scale[i/n] * *weight_scale));
}

template<int D, int BN, bool Fused>
int launch(const uint8_t* a, const uint8_t* a_sf, const float* ag, const uint32_t* words, const bf* scale,
           const bf* center, const float* wg, bf* out, float* parts, int* counters, int m, int n, int k, int split,
           cudaStream_t stream, const uint8_t* encoded = nullptr, const uint8_t* encoded_sf = nullptr) {
    if (n % BN || split > k/kTile) return cudaErrorInvalidValue;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(n/BN, split); cfg.blockDim = dim3(BN*4); cfg.stream = stream;
    cfg.attrs = &attr; cfg.numAttrs = 1;
    auto status = cudaLaunchKernelEx(&cfg, ae_slice_tiered_skinny<D, BN, Fused>, a, a_sf, ag, words, scale,
                                    center, wg, out, parts, counters, m, n, k, encoded, encoded_sf);
    if (status == cudaSuccess && !Fused && split > 1) {
        ae_tiered_reduce<<<(m*n+255)/256, 256, 0, stream>>>(parts, ag, wg, out, m, n, split);
        status = cudaGetLastError();
    }
    return status;
}

struct PackedSite {
    const uint32_t* words;
    const bf* scales;
    const bf* center;
    const float* global_scale;
    uint8_t* encoded;
    uint8_t* encoded_sf;
};

template<int Depth>
__global__ void ae_tiered_pack_weights_batch(const PackedSite* descriptors, int n, int k) {
    constexpr bool fp4 = Depth <= 2;
    constexpr int channels = 32, groups = 8;
    __shared__ uint4 tile[groups][channels+1];
    const PackedSite p = descriptors[blockIdx.z];
    const int local_n = threadIdx.x % channels, local_k = threadIdx.x / channels;
    const int col = blockIdx.x*channels+local_n, group = blockIdx.y*groups+local_k;
    uint4 encoded = make_uint4(0,0,0,0);
    uint8_t sf;
    encode_weight<Depth>(p.words,p.scales,p.center,1.f / *p.global_scale,col,group,n,k,
                         reinterpret_cast<uint8_t*>(&encoded),&sf);
    tile[local_k][local_n] = encoded;
    if constexpr (fp4) p.encoded_sf[size_t(col)*(k/16)+group] = sf;
    __syncthreads();
    const int write_group = threadIdx.x % groups, write_row = threadIdx.x / groups;
    const size_t dst = size_t(blockIdx.x*channels+write_row)*(k/16)+blockIdx.y*groups+write_group;
    uint4 v = tile[write_group][write_row];
    if constexpr (fp4) reinterpret_cast<uint2*>(p.encoded)[dst] = make_uint2(v.x,v.y);
    else reinterpret_cast<uint4*>(p.encoded)[dst] = v;
}

}  // namespace

extern "C" int ae_tiered_pack(const bf* x, uint8_t* out, uint8_t* sf, float* scale, int m, int k, int bits,
                              int geglu, cudaStream_t stream) {
    if (m < 1 || m > kRows || k % 128 || k < 128) return cudaErrorInvalidValue;
    #define RUN(A,G) ae_tiered_activation<A,G><<<m,256,k*sizeof(float),stream>>>(x,out,sf,scale,k)
    if (bits <= 4) { if (geglu) RUN(true,true); else RUN(true,false); }
    else { if (geglu) RUN(false,true); else RUN(false,false); }
    #undef RUN
    return cudaGetLastError();
}

extern "C" int ae_tiered_gemm(const uint8_t* a, const uint8_t* sf, const float* ag, const uint32_t* words,
    const bf* scale, const bf* center, const float* wg, bf* out, float* parts, int* count,
    int m, int n, int k, int bits, int bn, int split, int fused, cudaStream_t stream) {
    if(m < 1 || m > kRows || k % 128 || k < 128 || split < 1 || (bn != 32 && bn != 64)) return cudaErrorInvalidValue;
    #define RUN(D,B,F) return launch<D,B,F>(a,sf,ag,words,scale,center,wg,out,parts,count,m,n,k,split,stream)
    #define ROUTE(D) if (bn == 32) {if(fused){RUN(D,32,true);}else{RUN(D,32,false);}} \
                     else {if(fused){RUN(D,64,true);}else{RUN(D,64,false);}}
    switch(bits){case 2:{ROUTE(1);}case 4:{ROUTE(2);}case 6:{ROUTE(3);}case 8:{ROUTE(4);}}
    #undef ROUTE
    #undef RUN
    return cudaErrorInvalidValue;
}

extern "C" int ae_tiered_pack_weights(const void* descriptors, int n, int k, int count, int bits, cudaStream_t stream) {
    if(n < 32 || n % 32 || k < 128 || k % 128 || count < 1) return cudaErrorInvalidValue;
    const auto* sites = static_cast<const PackedSite*>(descriptors);
    const dim3 grid(n/32, k/128, count);
    #define RUN(D) ae_tiered_pack_weights_batch<D><<<grid,256,0,stream>>>(sites,n,k)
    switch(bits){case 2: RUN(1); break; case 4: RUN(2); break; case 6: RUN(3); break; case 8: RUN(4); break;
                 default: return cudaErrorInvalidValue;}
    #undef RUN
    return cudaGetLastError();
}

extern "C" int ae_tiered_gemm_packed(const uint8_t* a, const uint8_t* sf, const float* ag, const uint8_t* w,
    const uint8_t* wsf, const float* wg, bf* out, float* parts, int* count,
    int m, int n, int k, int bits, int bn, int split, int fused, cudaStream_t stream) {
    if(m < 1 || m > kRows || k % 128 || k < 128 || split < 1 || (bn != 32 && bn != 64)) return cudaErrorInvalidValue;
    #define RUN(D,B,F) return launch<D,B,F>(a,sf,ag,nullptr,nullptr,nullptr,wg,out,parts,count,m,n,k,split,stream,w,wsf)
    #define ROUTE(D) if (bn == 32) {if(fused){RUN(D,32,true);}else{RUN(D,32,false);}} \
                     else {if(fused){RUN(D,64,true);}else{RUN(D,64,false);}}
    switch(bits){case 2:{ROUTE(1);}case 4:{ROUTE(2);}case 6:{ROUTE(3);}case 8:{ROUTE(4);}}
    #undef ROUTE
    #undef RUN
    return cudaErrorInvalidValue;
}
