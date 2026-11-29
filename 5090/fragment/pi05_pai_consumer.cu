// SPDX-License-Identifier: Apache-2.0
// BF16 producer/consumer pattern from the Xubo FlashRT-PAI prototype.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

using Bf16Pair = __nv_bfloat162;
constexpr int kChannels = 1024;
constexpr int kThreads = 256;
constexpr int kPairs = kChannels / 2;

__device__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

__global__ void qmq_pai_bf16_gate_norm_kernel(const Bf16Pair* delta, Bf16Pair* residual,
                                             const Bf16Pair* gate, const Bf16Pair* weight,
                                             const Bf16Pair* style, Bf16Pair* norm,
                                             Bf16Pair* new_gate, float eps) {
    const int row = blockIdx.x * kPairs;
    const int col = threadIdx.x;
    const int lane = col % 32;
    const int warp = col / 32;
    Bf16Pair rounded[2];
    float sum = 0;
    #pragma unroll
    for (int part = 0; part < 2; ++part) {
        const int index = row + col + part * kThreads;
        const auto x = __bfloat1622float2(delta[index]);
        const auto r = __bfloat1622float2(residual[index]);
        const auto g = __bfloat1622float2(gate[index]);
        rounded[part] = __floats2bfloat162_rn(r.x + x.x * g.x, r.y + x.y * g.y);
        residual[index] = rounded[part];
        const auto value = __bfloat1622float2(rounded[part]);
        sum += value.x * value.x + value.y * value.y;
    }
    __shared__ float partial[kThreads / 32];
    sum = warp_sum(sum);
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = warp_sum(lane < kThreads / 32 ? partial[lane] : 0.0f);
        if (lane == 0) partial[0] = sum;
    }
    __syncthreads();
    const float factor = rsqrtf(partial[0] / kChannels + eps);
    #pragma unroll
    for (int part = 0; part < 2; ++part) {
        const int channel = col + part * kThreads;
        const int index = row + channel;
        const int style_index = 3 * row + channel;
        const auto value = __bfloat1622float2(rounded[part]);
        const auto w = __bfloat1622float2(weight[channel]);
        const auto scale = __bfloat1622float2(style[style_index]);
        const auto shift = __bfloat1622float2(style[style_index + kPairs]);
        norm[index] = __floats2bfloat162_rn(
            value.x * factor * w.x * (1.0f + scale.x) + shift.x,
            value.y * factor * w.y * (1.0f + scale.y) + shift.y);
        new_gate[index] = style[style_index + 2 * kPairs];
    }
}

}  // namespace

extern "C" int qmq_pai_bf16_gate_norm(const Bf16Pair* delta, Bf16Pair* residual,
                                      const Bf16Pair* gate, const Bf16Pair* weight,
                                      const Bf16Pair* style, Bf16Pair* norm,
                                      Bf16Pair* new_gate, int rows, float eps,
                                      cudaStream_t stream) {
    if (rows != 10) return cudaErrorInvalidValue;
    qmq_pai_bf16_gate_norm_kernel<<<rows, kThreads, 0, stream>>>(
        delta, residual, gate, weight, style, norm, new_gate, eps);
    return cudaGetLastError();
}
