// Decode the selected QG128 prefix directly into a reusable native operand.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

namespace {
using bf = __nv_bfloat16;
enum Layout { Cutlass4, Skinny4, Row8, Interleaved4, Interleaved8 };

__device__ __forceinline__ uint8_t scale_ceil(float v) {
    if (v <= 0.f) return 0;
    if (v > 240.f) return 0xFE;
    const uint32_t bits = __float_as_uint(v);
    int exponent = int((bits >> 23) & 255) - 120;
    if (exponent <= 0) return min(8, max(1, int(ceilf(v * 512.f))));
    int mantissa = int((bits & 0x7fffff) + 0xfffff) >> 20;
    if (mantissa == 8) { mantissa = 0; ++exponent; }
    return exponent >= 15 ? 0xFE : (exponent << 3) | mantissa;
}

__device__ __forceinline__ float scale_value(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    return e == 0 ? float(m) * (1.f / 512.f) : ldexpf(1.f + float(m) * .125f, e - 7);
}

__device__ __forceinline__ uint32_t weight_nibble(float v) {
    const float a = fabsf(v);
    const unsigned mag = unsigned(a >= .25f) + unsigned(a >= .75f) + unsigned(a >= 1.25f) + unsigned(a >= 1.75f)
                       + unsigned(a >= 2.5f) + unsigned(a >= 3.5f) + unsigned(a >= 5.f);
    return mag | (v < 0.f ? 8u : 0u);
}

template<int Depth, Layout Format, bool Interleaved=false, bool Band=false>
__global__ void qg128_transcode(const uint32_t* words, const bf* scale, const bf* center, const float* global_scale,
                                uint8_t* out, uint8_t* out_scale, int src_k, int src_n, int k, int n, int band_first=0) {
    constexpr int tile_n = 32, tile_g = 8;
    using Packet = std::conditional_t<Format == Row8, uint4, uint2>;
    __shared__ Packet tile[tile_g][tile_n + 1];
    const int lane_n = threadIdx.x % tile_n, lane_g = threadIdx.x / tile_n;
    const int row = blockIdx.x * tile_n + lane_n, group = blockIdx.y * tile_g + lane_g;
    const int src_groups = (src_k + 15) / 16;
    int src_row = Interleaved ? row/2+(row%2)*(src_n/2) : row;
    if constexpr (Band) src_row=row+band_first+(row>=n/2 ? (src_n-n)/2 : 0);
    const int src_index = group * src_n + src_row;
    const size_t stride = size_t(src_groups) * src_n;
    float v[16] = {};
    float peak = 0.f;
    if (src_row < src_n && group < src_groups) {
        uint32_t p[Depth];
        #pragma unroll
        for (int plane = 0; plane < Depth; ++plane) p[plane] = words[plane * stride + src_index];
        const int affine = (group / 8) * src_n + src_row;
        const float s = __bfloat162float(scale[affine]), z = __bfloat162float(center[affine]);
        constexpr float unit = 1.f / (1 << (2 * (Depth - 1)));
        constexpr float offset = 2.f - .5f * unit;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint32_t digit = (p[0] >> (2*j)) & 3;
            #pragma unroll
            for (int plane = 1; plane < Depth; ++plane) digit = (digit << 2) | ((p[plane] >> (2*j)) & 3);
            const float x = __bfloat162float(__float2bfloat16_rn(fmaf(float(digit)*unit-offset,s,z)));
            v[j] = group * 16 + j < src_k ? x : 0.f;
            if constexpr (Format != Row8) peak = fmaxf(peak, fabsf(v[j]));
        }
    }
    Packet packet{};
    if constexpr (Format == Row8) {
        uint16_t* dst = reinterpret_cast<uint16_t*>(&packet);
        const float inv = 1.f / *global_scale;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a = v[2*i]*inv, b = v[2*i+1]*inv;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(dst[i]) : "f"(a), "f"(b));
        }
    } else {
        const float gs = *global_scale;
        const uint8_t code = scale_ceil((peak/6.f) * (1.f/gs));
        const float combined = scale_value(code)*gs;
        const float inv = combined > 0.f ? 1.f / combined : 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            packet.x |= weight_nibble(v[i]*inv) << (i*4);
            packet.y |= weight_nibble(v[i+8]*inv) << (i*4);
        }
        if constexpr (Format == Cutlass4) {
            const int swz = (row / 128 * (k / 64) + group / 4)*512 + (row % 32)*16 + (row / 32 % 4)*4 + group%4;
            out_scale[swz] = code;
        } else {
            const size_t frag = size_t(row/8) * (k/128) + group/8;
            out_scale[(frag*8 + row%8)*8 + group%8] = code;
        }
    }

    if constexpr (Format == Skinny4) {
        const size_t frag = size_t(row/8) * (k/128) + group/8;
        const int piece = (group%8)/2, lane = (row%8)*4 + (group%2)*2;
        auto* bytes = reinterpret_cast<uint32_t*>(out);
        bytes[(frag*32 + lane)*4 + piece] = packet.x;
        bytes[(frag*32 + lane+1)*4 + piece] = packet.y;
    } else {
        tile[lane_g][lane_n] = packet;
        __syncthreads();
        const int write_g = threadIdx.x % tile_g, write_n = threadIdx.x / tile_g;
        const int dst_row = blockIdx.x * tile_n + write_n, dst_group = blockIdx.y * tile_g + write_g;
        reinterpret_cast<Packet*>(out)[size_t(dst_row)*(k/16) + dst_group] = tile[write_g][write_n];
    }
}

}  // namespace

extern "C" int pi05_qg128_gate_band_transcode(const uint32_t* words, const bf* scale, const bf* center, const float* gs,
                                              uint8_t* data, int k, int src_n, int n, int bits, int band_first,
                                              cudaStream_t stream) {
    if (k<=0 || k%128 || n<=0 || n%64 || src_n%2 || band_first<0 || band_first+n/2>src_n/2)
        return cudaErrorInvalidValue;
    const dim3 grid(n/32,k/128);
    if (bits==6) qg128_transcode<3,Row8,false,true><<<grid,256,0,stream>>>(words,scale,center,gs,data,nullptr,k,src_n,k,n,band_first);
    else if (bits==8) qg128_transcode<4,Row8,false,true><<<grid,256,0,stream>>>(words,scale,center,gs,data,nullptr,k,src_n,k,n,band_first);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
extern "C" int pi05_qg128_transcode(const uint32_t* words, const bf* scale, const bf* center, const float* gs,
                                    uint8_t* data, uint8_t* sf, int src_k, int src_n, int k, int n,
                                    int bits, int layout, cudaStream_t stream) {
    if (k % 128 || n % 32 || src_k <= 0 || src_n <= 0 || src_k > k || src_n > n) return cudaErrorInvalidValue;
    if ((layout==Interleaved4 || layout==Interleaved8) && src_n!=n) return cudaErrorInvalidValue;
    const dim3 grid(n/32,k/128);
    #define RUN(D,F) qg128_transcode<D,F><<<grid,256,0,stream>>>(words,scale,center,gs,data,sf,src_k,src_n,k,n)
    if (layout == Cutlass4 && bits == 2) RUN(1,Cutlass4);
    else if (layout == Cutlass4 && bits == 4) RUN(2,Cutlass4);
    else if (layout == Skinny4 && bits == 2) RUN(1,Skinny4);
    else if (layout == Skinny4 && bits == 4) RUN(2,Skinny4);
    else if (layout == Row8 && bits == 6) RUN(3,Row8);
    else if (layout == Row8 && bits == 8) RUN(4,Row8);
    else if (layout == Interleaved4 && bits == 2) qg128_transcode<1,Cutlass4,true><<<grid,256,0,stream>>>(words,scale,center,gs,data,sf,src_k,src_n,k,n);
    else if (layout == Interleaved4 && bits == 4) qg128_transcode<2,Cutlass4,true><<<grid,256,0,stream>>>(words,scale,center,gs,data,sf,src_k,src_n,k,n);
    else if (layout == Interleaved8 && bits == 6) qg128_transcode<3,Row8,true><<<grid,256,0,stream>>>(words,scale,center,gs,data,sf,src_k,src_n,k,n);
    else if (layout == Interleaved8 && bits == 8) qg128_transcode<4,Row8,true><<<grid,256,0,stream>>>(words,scale,center,gs,data,sf,src_k,src_n,k,n);
    else return cudaErrorInvalidValue;
    #undef RUN
    return cudaGetLastError();
}
