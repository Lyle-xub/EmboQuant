// Fixed 8:1 D=256 π0.5 expert attention. The warp-MMA layout is adapted
// from the read-only Orin split-KV implementation. Splits and Q tiling are
// selected on Thor, including the 20-CTA combine grid.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

namespace {
__device__ __forceinline__ void copy16(void *dst, const void *src, bool valid) {
    const unsigned addr = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(addr), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

__device__ __forceinline__ uint4 load_a(const void *src) {
    const unsigned addr = __cvta_generic_to_shared(src);
    uint4 a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr));
    return a;
}

constexpr int heads = 8;
constexpr int queries = 10 * heads;
constexpr int channels = 256;
constexpr int warps = 8;
constexpr unsigned full_warp = 0xffffffff;

template<int QueryRows, int split_rows>
struct Tile {
    __nv_bfloat16 q[QueryRows][channels];
    __nv_bfloat16 k[split_rows][channels];
    __nv_bfloat16 v[split_rows][channels];
    __nv_bfloat16 p[QueryRows][(split_rows + 63) / 64 * 64];
    float inv_mass[QueryRows];
};

// Select a distinct pair of shared-memory banks for each row in an LDSM
// octet while keeping each cp.async sector 16-byte aligned.
__device__ __forceinline__ int swizzled(int row, int col) {
    return col ^ ((row & 7) * 8);
}

template<bool Transpose>
__device__ __forceinline__ uint2 load_b(const void *src) {
    const unsigned address = __cvta_generic_to_shared(src);
    uint2 b;
    if constexpr (Transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                     : "=r"(b.x), "=r"(b.y) : "r"(address));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(b.x), "=r"(b.y) : "r"(address));
    }
    return b;
}

__device__ __forceinline__ void mma(float (&d)[4], uint4 a, uint2 b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ float reduce4_max(float x) {
    x = fmaxf(x, __shfl_xor_sync(full_warp, x, 1));
    return fmaxf(x, __shfl_xor_sync(full_warp, x, 2));
}

__device__ __forceinline__ float reduce4_sum(float x) {
    x += __shfl_xor_sync(full_warp, x, 1);
    return x + __shfl_xor_sync(full_warp, x, 2);
}

template<int Splits, int QueryRows, int split_rows>
__global__ __launch_bounds__(warps * 32) void expert_attention_split(
    const __nv_bfloat16 *q, const __nv_bfloat16 *k, const __nv_bfloat16 *v,
    const __nv_bfloat16 *bias, __half *partial, float *lse, int kv_rows, int q_stride, bool causal) {
    extern __shared__ __align__(16) unsigned char storage[];
    auto &tile = *reinterpret_cast<Tile<QueryRows, split_rows> *>(storage);
    const int split = blockIdx.x;
    const int first = blockIdx.y * QueryRows;
    const int begin = split * kv_rows / Splits;
    const int size = (split + 1) * kv_rows / Splits - begin;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int sector = lane * 8;

    for (int row = warp; row < QueryRows; row += warps) {
        const int logical = first + row;
        const int source = logical < queries ? logical : 0;
        copy16(&tile.q[row][swizzled(row, sector)],
               q + (source / heads) * q_stride + (source % heads) * channels + sector, logical < queries);
    }
    for (int row = warp; row < split_rows; row += warps) {
        const int source = row < size ? begin + row : 0;
        copy16(&tile.k[row][swizzled(row, sector)],
                     k + source * channels + sector, row < size);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    for (int row = warp; row < split_rows; row += warps) {
        const int source = row < size ? begin + row : 0;
        copy16(&tile.v[row][swizzled(row, sector)],
                     v + source * channels + sector, row < size);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();

    const int a_col = lane / 16 * 8;
    const int fragment_row = lane / 4;
    const int fragment_col = (lane % 4) * 2;
    if (warp < QueryRows / 16) {
        const int a_row = warp * 16 + lane % 16;
        float score[split_rows / 8][4] = {};
        #pragma unroll 4
        for (int c = 0; c < channels; c += 16) {
            const uint4 a = load_a(&tile.q[a_row][swizzled(a_row, c + a_col)]);
            #pragma unroll
            for (int j = 0; j < split_rows / 8; ++j) {
                const int b_row = j * 8 + lane % 8;
                const int b_col = c + (lane / 8 % 2) * 8;
                mma(score[j], a, load_b<false>(&tile.k[b_row][swizzled(b_row, b_col)]));
            }
        }

        float maximum[2] = {-CUDART_INF_F, -CUDART_INF_F};
        #pragma unroll
        for (int j = 0; j < split_rows / 8; ++j) {
            #pragma unroll
            for (int col = 0; col < 2; ++col) {
                const int row = j * 8 + fragment_col + col;
                const int key = begin + row;
                const float add = row < size ? (bias ? __bfloat162float(bias[key]) : 0.f) : -CUDART_INF_F;
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int query = first + warp * 16 + fragment_row + r * 8;
                    const bool future = causal && key > kv_rows - 10 + query / heads;
                    float &x = score[j][r * 2 + col];
                    x = future ? -CUDART_INF_F : fmaf(x, 1.f / 16, add);
                    maximum[r] = fmaxf(maximum[r], x);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = warp * 16 + fragment_row + r * 8;
            const float max_logit = reduce4_max(maximum[r]);
            float mass = 0.f;
            #pragma unroll
            for (int j = 0; j < split_rows / 8; ++j) {
                const float p0 = max_logit == -CUDART_INF_F ? 0.f : __expf(score[j][r * 2] - max_logit);
                const float p1 = max_logit == -CUDART_INF_F ? 0.f : __expf(score[j][r * 2 + 1] - max_logit);
                mass += p0 + p1;
                const int col = swizzled(row, j * 8 + fragment_col);
                *reinterpret_cast<__nv_bfloat162 *>(&tile.p[row][col]) = __floats2bfloat162_rn(p0, p1);
            }
            mass = reduce4_sum(mass);
            if (fragment_col == 0) {
                tile.inv_mass[row] = mass > 0.f ? __frcp_rn(mass) : 0.f;
                if (first + row < queries)
                    lse[(first + row) * Splits + split] = mass > 0.f ? max_logit + __logf(mass) : -CUDART_INF_F;
            }
        }
    }

    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    // Reuse the V fragments across 16-row Q tiles in this CTA.
    uint2 v_frag[split_rows / 16][4];
    #pragma unroll
    for (int part = 0; part < split_rows / 16; ++part) {
        const int row = part * 16 + lane % 16;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = warp * 32 + j * 8;
            v_frag[part][j] = load_b<true>(&tile.v[row][swizzled(row, col)]);
        }
    }
    #pragma unroll 1
    for (int query = 0; query < QueryRows && first + query < queries; query += 16) {
        const int a_row = query + lane % 16;
        float value[4][4] = {};
        #pragma unroll
        for (int part = 0; part < split_rows / 16; ++part) {
            const uint4 p = load_a(&tile.p[a_row][swizzled(a_row, part * 16 + a_col)]);
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                mma(value[j], p, v_frag[part][j]);
        }
        const int row0 = query + fragment_row, row1 = row0 + 8;
        const float inv0 = tile.inv_mass[row0], inv1 = tile.inv_mass[row1];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = warp * 32 + j * 8 + fragment_col;
            const int output_row = first + row0;
            auto *out = reinterpret_cast<__half2 *>(partial + (split * queries + output_row) * channels + col);
            out[0] = __floats2half2_rn(value[j][0] * inv0, value[j][1] * inv0);
            out[8 * channels / 2] = __floats2half2_rn(value[j][2] * inv1, value[j][3] * inv1);
        }
    }
}

__device__ __forceinline__ float2 unpack_half2(unsigned int word) {
    const __half2_raw raw{static_cast<unsigned short>(word), static_cast<unsigned short>(word >> 16)};
    return __half22float2(__half2(raw));
}

template<int Splits>
__global__ void expert_attention_combine(const __half *partial, const float *lse, __nv_bfloat16 *out) {
    constexpr int rows_per_cta = 4;
    const int row = blockIdx.x * rows_per_cta + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int col = lane * 8;
    const float split_lse = lane < Splits ? lse[row * Splits + lane] : -CUDART_INF_F;
    float max_lse = fmaxf(split_lse, __shfl_xor_sync(full_warp, split_lse, 16));
    #pragma unroll
    for (int step = 8; step > 0; step /= 2)
        max_lse = fmaxf(max_lse, __shfl_xor_sync(full_warp, max_lse, step));
    const float weight = max_lse == -CUDART_INF_F ? 0.f : __expf(split_lse - max_lse);
    float sum = weight;
    #pragma unroll
    for (int step = 16; step > 0; step /= 2)
        sum += __shfl_xor_sync(full_warp, sum, step);

    float4 low = {}, high = {};
    #pragma unroll 4
    for (int split = 0; split < Splits; ++split) {
        const uint4 value = *reinterpret_cast<const uint4 *>(partial + (split * queries + row) * channels + col);
        const float alpha = __shfl_sync(full_warp, weight, split);
        const float2 a = unpack_half2(value.x), b = unpack_half2(value.y);
        const float2 c = unpack_half2(value.z), d = unpack_half2(value.w);
        low.x = fmaf(alpha, a.x, low.x);
        low.y = fmaf(alpha, a.y, low.y);
        low.z = fmaf(alpha, b.x, low.z);
        low.w = fmaf(alpha, b.y, low.w);
        high.x = fmaf(alpha, c.x, high.x);
        high.y = fmaf(alpha, c.y, high.y);
        high.z = fmaf(alpha, d.x, high.z);
        high.w = fmaf(alpha, d.y, high.w);
    }
    const float inv = sum > 0.f ? __frcp_rn(sum) : 0.f;
    auto *dest = reinterpret_cast<__nv_bfloat162 *>(out + row * channels + col);
    dest[0] = __floats2bfloat162_rn(low.x * inv, low.y * inv);
    dest[1] = __floats2bfloat162_rn(low.z * inv, low.w * inv);
    dest[2] = __floats2bfloat162_rn(high.x * inv, high.y * inv);
    dest[3] = __floats2bfloat162_rn(high.z * inv, high.w * inv);
}

template<int Splits, int Q, int K>
int launch(const __nv_bfloat16 *q, const __nv_bfloat16 *k, const __nv_bfloat16 *v,
           const __nv_bfloat16 *bias, __half *partial, float *lse, __nv_bfloat16 *out,
           int rows, int q_stride, bool causal, cudaStream_t stream) {
    constexpr int smem = sizeof(Tile<Q, K>);
    auto err = cudaFuncSetAttribute(expert_attention_split<Splits,Q,K>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (err != cudaSuccess) return err;
    expert_attention_split<Splits,Q,K><<<dim3(Splits,(queries+Q-1)/Q),warps*32,smem,stream>>>(
        q, k, v, bias, partial, lse, rows, q_stride, causal);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    expert_attention_combine<Splits><<<20,128,0,stream>>>(partial, lse, out);
    return cudaGetLastError();
}
}  // namespace

extern "C" int ms_pi05_expert_attention(const void *q, const void *k, const void *v, const void *bias,
                                         void *partial, float *lse, void *out, int rows, int q_stride,
                                         int causal, void *stream) {
    if (!q || !k || !v || !partial || !lse || !out || rows <= 0 || rows > 600 ||
        q_stride < 8 * 256 || q_stride % 8 || (causal && rows < 10) ||
        ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) |
          reinterpret_cast<uintptr_t>(v) | reinterpret_cast<uintptr_t>(partial) |
          reinterpret_cast<uintptr_t>(out)) & 15)) return cudaErrorInvalidValue;
    const auto *qp = static_cast<const __nv_bfloat16*>(q);
    const auto *kp = static_cast<const __nv_bfloat16*>(k);
    const auto *vp = static_cast<const __nv_bfloat16*>(v);
    const auto *b = static_cast<const __nv_bfloat16*>(bias);
    auto *p = static_cast<__half*>(partial);
    auto *o = static_cast<__nv_bfloat16*>(out);
    auto s = static_cast<cudaStream_t>(stream);
    return launch<10,32,64>(qp, kp, vp, b, p, lse, o, rows, q_stride, causal, s);
}
