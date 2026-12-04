#include "emboquant/runtime_api.h"
#include "emboquant/hierarchical_reuse.cuh"
#include <cuda_runtime.h>
#include <climits>

namespace {
using namespace emboquant::reuse;
constexpr int block = 256;

// Anchor steps return the original branch update. Only the reusable snapshot
// is quantized when the model dimensions require the compact cache.
template <bool Compact>
__global__ void store_branch(const bf16 *x, const bf16 *gate, const bf16 *branch, bf16 *out,
                             void *cache, float *scales, int d, int gate_rows) {
    int row = blockIdx.x, base = row * d, gate_base = gate_rows == 1 ? 0 : base;
    float scale = 1.f;
    if constexpr (Compact) {
        __shared__ float maxima[block];
        float peak = 0;
        for (int c = threadIdx.x; c < d; c += block)
            peak = fmaxf(peak, fabsf(float(branch[base + c])));
        maxima[threadIdx.x] = peak;
        __syncthreads();
        for (int n = block / 2; n; n >>= 1) {
            if (threadIdx.x < n)
                maxima[threadIdx.x] = fmaxf(maxima[threadIdx.x], maxima[threadIdx.x + n]);
            __syncthreads();
        }
        scale = maxima[0] == 0.f ? 1.f : fmaxf(maxima[0] / 448.f, 1.17549435e-38f);
        if (!threadIdx.x)
            scales[row] = scale;
    }
    for (int c = threadIdx.x; c < d; c += block) {
        int i = base + c;
        bf16 value = branch[i];
        if constexpr (Compact)
            static_cast<__nv_fp8_e4m3 *>(cache)[i] = __nv_fp8_e4m3(float(value) / scale);
        else
            static_cast<bf16 *>(cache)[i] = value;
        out[i] = __float2bfloat16_rn(fmaf(float(gate[gate_base + c]), float(value), float(x[i])));
    }
}

__global__ void apply(const bf16 *x, const bf16 *ga, const bf16 *gb, const void *ba, const void *bb,
                      const float *sa, const float *sb, bf16 *out, int size, int d, int ag,
                      int bg) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size)
        return;
    int row = i / d, col = i % d;
    bf16 y = __float2bfloat16_rn(
        fmaf(float(ga[ag == 1 ? col : i]), cached(ba, sa, row, i), float(x[i])));
    if (bb)
        y = __float2bfloat16_rn(
            fmaf(float(gb[bg == 1 ? col : i]), cached(bb, sb, row, i), float(y)));
    out[i] = y;
}
} // namespace

extern "C" int ms_reuse_store(const void *x, const void *gate, const void *branch, void *out,
                              void *cache, float *scale, int m, int d, int gate_rows,
                              void *stream) {
    if (!x || !gate || !branch || !out || !cache || m <= 0 || d <= 0 || m > INT_MAX / d ||
        (gate_rows != 1 && gate_rows != m))
        return cudaErrorInvalidValue;
    auto s = static_cast<cudaStream_t>(stream);
    if (scale)
        store_branch<true><<<m, block, 0, s>>>((const bf16 *)x, (const bf16 *)gate,
                                               (const bf16 *)branch, (bf16 *)out, cache, scale, d,
                                               gate_rows);
    else
        store_branch<false><<<m, block, 0, s>>>((const bf16 *)x, (const bf16 *)gate,
                                                (const bf16 *)branch, (bf16 *)out, cache, nullptr,
                                                d, gate_rows);
    return cudaGetLastError();
}
extern "C" int ms_reuse_gated_residual(const void *x, const void *ga, const void *gb,
                                       const void *ba, const void *bb, const float *sa,
                                       const float *sb, void *out, int m, int d, int ag, int bg,
                                       void *stream) {
    if (!x || !ga || !ba || !out || bool(bb) != bool(gb) || (!bb && sb) || m <= 0 || d <= 0 ||
        m > (INT_MAX - block) / d || (ag != 1 && ag != m) || (bb && bg != 1 && bg != m))
        return cudaErrorInvalidValue;
    apply<<<(m * d + block - 1) / block, block, 0, static_cast<cudaStream_t>(stream)>>>(
        (const bf16 *)x, (const bf16 *)ga, (const bf16 *)gb, ba, bb, sa, sb, (bf16 *)out, m * d, d,
        ag, bg);
    return cudaGetLastError();
}
