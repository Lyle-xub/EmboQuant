#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {
constexpr int kThreads = 256;

__global__ void groot_fp16_to_bf16(const half2* source, __nv_bfloat162* target, int pairs) {
  for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < pairs; i += blockDim.x*gridDim.x) {
    const float2 x = __half22float2(source[i]);
    target[i] = __floats2bfloat162_rn(x.x, x.y);
  }
}

__device__ __forceinline__ half rounded(float v) { return __float2half_rn(v); }

__device__ __forceinline__ half native_gelu(half x) {
  const float v = __half2float(x);
  const float t = tanhf(0.7978845608f * (v + 0.044715f * v * v * v));
  return rounded(v * 0.5f * (1.0f + t));
}

template<bool Bias, int Tail>
__global__ void groot_bf16_epilogue(const __nv_bfloat162* result, const half2* bias,
                                  half2* output, half2* residual, int pairs, int cols) {
  for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < pairs; i += blockDim.x*gridDim.x) {
    const float2 x = __bfloat1622float2(result[i]);
    half lo = rounded(x.x);
    half hi = rounded(x.y);
    if constexpr (Bias) {
      const float2 b = __half22float2(bias[i % cols]);
      lo = rounded(__half2float(lo) + b.x);
      hi = rounded(__half2float(hi) + b.y);
    }
    if constexpr (Tail == 1) {
      lo = native_gelu(lo);
      hi = native_gelu(hi);
    }
    output[i] = __halves2half2(lo,hi);
    if constexpr (Tail == 2) {
      const float2 r = __half22float2(residual[i]);
      residual[i] = __halves2half2(rounded(r.x + __half2float(lo)), rounded(r.y + __half2float(hi)));
    }
  }
}

int grid_for(int pairs) {
  const int blocks = (pairs + kThreads - 1)/kThreads;
  return blocks < 1024 ? blocks : 1024;
}
}

extern "C" int groot_projection_ingress(const half2* source, __nv_bfloat162* target, int count, cudaStream_t stream) {
  if (!source || !target || count <= 0 || count % 2) return cudaErrorInvalidValue;
  const int pairs = count/2;
  groot_fp16_to_bf16<<<grid_for(pairs),kThreads,0,stream>>>(source,target,pairs);
  return cudaPeekAtLastError();
}

extern "C" int groot_projection_egress(const __nv_bfloat162* source, const half2* bias, half2* target,
                                      half2* residual, int rows, int cols, int tail, cudaStream_t stream) {
  if (!source || !target || rows <= 0 || cols <= 0 || cols % 2 || tail < 0 || tail > 2 ||
      (tail && !bias) || (tail == 2 && (!residual || residual == target))) return cudaErrorInvalidValue;
  const int pairs = rows*cols/2;
  const int grid = grid_for(pairs);
  if (tail == 2) groot_bf16_epilogue<true,2><<<grid,kThreads,0,stream>>>(source,bias,target,residual,pairs,cols/2);
  else if (tail == 1) groot_bf16_epilogue<true,1><<<grid,kThreads,0,stream>>>(source,bias,target,residual,pairs,cols/2);
  else if (bias) groot_bf16_epilogue<true,0><<<grid,kThreads,0,stream>>>(source,bias,target,residual,pairs,cols/2);
  else groot_bf16_epilogue<false,0><<<grid,kThreads,0,stream>>>(source,bias,target,residual,pairs,cols/2);
  return cudaPeekAtLastError();
}
