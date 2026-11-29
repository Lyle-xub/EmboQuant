#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace {

constexpr int blocks = 80;
constexpr int threads = 256;

__device__ __forceinline__ float rounded(__half v) {
    return __bfloat162float(__float2bfloat16_rn(__half2float(v)));
}

__device__ __forceinline__ float cta_max(float v) {
    __shared__ float groups[threads / 32];
    const unsigned lane = threadIdx.x & 31;
    const unsigned group = threadIdx.x >> 5;
    #pragma unroll
    for (int step = 16; step; step >>= 1)
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, step));
    if (lane == 0) groups[group] = v;
    __syncthreads();
    const float x = lane < threads / 32 ? groups[lane] : 0.f;
    v = x;
    #pragma unroll
    for (int step = (threads / 32) / 2; step; step >>= 1)
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, step));
    return __shfl_sync(0xffffffffu, v, 0);
}

__global__ void groot_prefix_a8_amax(const __half2* input, int pairs, float* partials) {
    float m = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < pairs; i += gridDim.x * blockDim.x) {
        const __half2 v = input[i];
        m = fmaxf(m, fmaxf(fabsf(rounded(__low2half(v))), fabsf(rounded(__high2half(v)))));
    }
    m = cta_max(m);
    if (threadIdx.x == 0) partials[blockIdx.x] = m;
}

__global__ void groot_prefix_a8_pack(const __half2* input, __nv_fp8x2_storage_t* output, int pairs,
    const float* partials, float* gain, const float* weight_gain, float* combined) {
    const float m = threadIdx.x < blocks ? partials[threadIdx.x] : 0.f;
    const float s = fmaxf(cta_max(m), 1.e-9f) / 448.f;
    // Every CTA has the same maximum, so one designated lane can expose its
    // descale to the subsequent GEMM without a separate reduction launch.
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *gain = s;
        *combined = s * *weight_gain;
    }
    const float inv = 1.f / s;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < pairs; i += gridDim.x * blockDim.x) {
        const __half2 a = input[i];
        const float2 v = make_float2(rounded(__low2half(a)) * inv, rounded(__high2half(a)) * inv);
        output[i] = __nv_cvt_float2_to_fp8x2(v, __NV_SATFINITE, __NV_E4M3);
    }
}

__global__ void groot_prefix_set_alpha(const float* act, const float* weight, float* combined) {
    *combined = *act * *weight;
}

}  // namespace

extern "C" int groot_prefix_quantize(const void* input, void* output, int count, float* partials,
    float* activation_gain, const float* weight_gain, float* combined_alpha, cudaStream_t stream) {
    if (!input || !output || count < 2 || count % 2 || !partials || !activation_gain || !weight_gain || !combined_alpha)
        return int(cudaErrorInvalidValue);
    const int pairs = count / 2;
    groot_prefix_a8_amax<<<blocks, threads, 0, stream>>>(static_cast<const __half2*>(input), pairs, partials);
    groot_prefix_a8_pack<<<blocks, threads, 0, stream>>>(static_cast<const __half2*>(input),
        static_cast<__nv_fp8x2_storage_t*>(output), pairs, partials, activation_gain, weight_gain, combined_alpha);
    return int(cudaPeekAtLastError());
}

extern "C" int groot_prefix_reuse_a8(const float* activation_gain, const float* weight_gain, float* combined_alpha,
    cudaStream_t stream) {
    if (!activation_gain || !weight_gain || !combined_alpha) return int(cudaErrorInvalidValue);
    groot_prefix_set_alpha<<<1, 1, 0, stream>>>(activation_gain, weight_gain, combined_alpha);
    return int(cudaPeekAtLastError());
}
