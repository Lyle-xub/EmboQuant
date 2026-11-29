#include "common.cuh"
template<typename T>
__global__ void absmax_kernel(const T* __restrict__ x, float* max_val, int n) {
    using T2 = typename packed2<T>::type;
    extern __shared__ float shared[];
    const T2* x2 = reinterpret_cast<const T2*>(x);
    int n2 = n >> 1;
    float local_max = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n2; i += gridDim.x * blockDim.x) {
        T2 val = x2[i];
        local_max = fmaxf(local_max, fmaxf(fabsf(to_f32(val.x)), fabsf(to_f32(val.y))));
    }
    // Warp-level max reduction
    local_max = warp_reduce_max(local_max);
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    if (lane == 0) shared[warp_id] = local_max;
    __syncthreads();
    int num_warps = blockDim.x >> 5;
    local_max = (threadIdx.x < num_warps) ? shared[threadIdx.x] : 0.0f;
    if (warp_id == 0) local_max = warp_reduce_max(local_max);
    if (threadIdx.x == 0) atomicMax((int*)max_val, __float_as_int(local_max));
}
template<typename T>
__global__ void quantize_fp8_kernel_generic(const T* __restrict__ input,
                                     __nv_fp8_e4m3* __restrict__ output,
                                     const float* scale, int n) {
    using T2 = typename packed2<T>::type;
    const T2* in2 = reinterpret_cast<const T2*>(input);
    int n2 = n >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n2) {
        float inv_s = 1.0f / (*scale);
        T2 val = in2[idx];
        float v0 = to_f32(val.x) * inv_s, v1 = to_f32(val.y) * inv_s;
        output[2*idx]   = __nv_fp8_e4m3(fminf(fmaxf(v0, -448.0f), 448.0f));
        output[2*idx+1] = __nv_fp8_e4m3(fminf(fmaxf(v1, -448.0f), 448.0f));
    }
}
__global__ void compute_scale_kernel(const float* d_absmax, float* d_scale) {
    float amax = *d_absmax;
    float scale = amax / 448.0f;
    if (scale < 1e-12f) scale = 1e-12f;
    *d_scale = scale;
}
void quantize_fp8_device(const __nv_bfloat16* input, __nv_fp8_e4m3* output,
                          float* d_scale, int n, cudaStream_t stream) {
    cudaMemsetAsync(d_scale, 0, sizeof(float), stream);

    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;
    absmax_kernel<__nv_bfloat16><<<blocks, threads, threads * sizeof(float), stream>>>(input, d_scale, n);

    compute_scale_kernel<<<1, 1, 0, stream>>>(d_scale, d_scale);

    int n2 = n >> 1;
    blocks = (n2 + threads - 1) / threads;
    quantize_fp8_kernel_generic<__nv_bfloat16><<<blocks, threads, 0, stream>>>(input, output, d_scale, n);
}
extern "C" void rtx_norm_reference(const __nv_bfloat16* x, __nv_fp8_e4m3* y, float* gain,int n,cudaStream_t stream) {quantize_fp8_device(x,y,gain,n,stream);}
