#include "common.cuh"
#include "fp4/nvfp4_skinny_common.cuh"
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
using bf = __nv_bfloat16;
using flash_rt::nvfp4_skinny::quant_block16;

__device__ __forceinline__ float rounded(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float sum_partials(const float* parts, size_t where,
                                              int elements, int splits) {
    float total = 0.f;
    for (int s = 0; s < splits; ++s) total += parts[size_t(s)*elements + where];
    return total;
}

__device__ __forceinline__ void pack_row(float* values, float* scratch, int row, int k,
                                        uint8_t* out, uint8_t* sf, float* scale) {
    float local = 0.f;
    for (int i = threadIdx.x; i < k; i += blockDim.x) local = fmaxf(local, fabsf(values[i]));
    const float peak = block_reduce_max(local, scratch);
    const float alpha = fmaxf(peak / 2688.f, 1.e-12f);
    if (threadIdx.x == 0) scale[row] = alpha;
    const float inv = 1.f / alpha;
    for (int i = threadIdx.x; i < k / 16; i += blockDim.x) {
        float v[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) v[j] = values[16*i+j] * inv;
        const size_t position = size_t(row)*(k/16) + i;
        quant_block16(v, out+8*position, sf+position);
    }
}

__global__ void w4_fused_ada_pack(const bf* x, const bf* weights, const bf* styles, bf* gate,
                                  uint8_t* out, uint8_t* sf, float* a_scale, int k, float eps) {
    if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
    extern __shared__ float values[];
    __shared__ float scratch[8];
    const int row = blockIdx.x;
    const bf* data = x + row*k;
    const bf* style = styles + row*3*k;
    float sq = 0.f;
    for (int i = 2*threadIdx.x; i < k; i += 2*blockDim.x) {
        const float a = __bfloat162float(data[i]), b = __bfloat162float(data[i+1]);
        sq += a*a+b*b;
    }
    float inv = rsqrtf(block_reduce_sum(sq, scratch)/k + eps);
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        const float norm = __bfloat162float(data[i]) * inv * __bfloat162float(weights[i]);
        values[i] = rounded(norm*(1.f+__bfloat162float(style[i])) + __bfloat162float(style[k+i]));
        gate[row*k+i] = style[2*k+i];
    }
    __syncthreads();
    pack_row(values, scratch, row, k, out, sf, a_scale);
}

__global__ void w4_fused_reduce_geglu_pack(const float* parts, const float* a_scale, const float* w_scale,
    uint8_t* out, uint8_t* sf, float* next_scale, int m, int hidden, int splits) {
    if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
    extern __shared__ float values[];
    __shared__ float scratch[8];
    const int row = blockIdx.x, n = 2*hidden;
    const float alpha = a_scale[row] * *w_scale;
    const int elements = m*n;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const size_t address = size_t(row)*n+i;
        const float first = rounded(sum_partials(parts, address, elements, splits)*alpha);
        const float second = rounded(sum_partials(parts, address+hidden, elements, splits)*alpha);
        const float gelu = first / (1.f+expf(-1.5957691216057308f*first*(1.f+.044715f*first*first)));
        values[i] = rounded(gelu*second);
    }
    __syncthreads();
    pack_row(values, scratch, row, hidden, out, sf, next_scale);
}

template<bool RESIDUAL>
__global__ void w4_row_reduce(const float* parts, const float* a_scale, const float* w_scale,
                               bf* out, const bf* gate, int m, int n, int splits) {
    int i = blockIdx.x*blockDim.x+threadIdx.x, mn = m*n;
    if (i < mn) {
        const float alpha = a_scale[i/n] * *w_scale;
        float value = sum_partials(parts, i, mn, splits)*alpha;
        if constexpr (RESIDUAL)
            value = __bfloat162float(out[i]) + rounded(value) * __bfloat162float(gate[i]);
        out[i] = __float2bfloat16_rn(value);
    }
}
} // namespace

extern "C" int pi05_w4_norm_pack(const bf* x, const bf* w, const bf* style, bf* gate,
    uint8_t* data, uint8_t* sf, float* scale, int m, int k, float eps, cudaStream_t stream) {
    if (m <= 0 || k <= 0 || k%16) return cudaErrorInvalidValue;
    w4_fused_ada_pack<<<m,256,k*sizeof(float),stream>>>(x,w,style,gate,data,sf,scale,k,eps);
    return cudaGetLastError();
}

extern "C" int pi05_w4_geglu_pack(const float* parts, const float* ag, const float* wg, uint8_t* data,
    uint8_t* sf, float* scale, int m, int hidden, int splits, cudaStream_t stream) {
    if (m <= 0 || hidden <= 0 || hidden%16 || splits <= 0) return cudaErrorInvalidValue;
    w4_fused_reduce_geglu_pack<<<m,256,hidden*sizeof(float),stream>>>(parts,ag,wg,data,sf,scale,m,hidden,splits);
    return cudaGetLastError();
}

extern "C" int pi05_w4_reduce(const float* parts, const float* ag, const float* wg, bf* out,
    const bf* gate, int m, int n, int splits, cudaStream_t stream) {
    if (m <= 0 || n <= 0 || splits <= 0) return cudaErrorInvalidValue;
    if (gate) w4_row_reduce<true><<<(m*n+255)/256,256,0,stream>>>(parts,ag,wg,out,gate,m,n,splits);
    else w4_row_reduce<false><<<(m*n+255)/256,256,0,stream>>>(parts,ag,wg,out,nullptr,m,n,splits);
    return cudaGetLastError();
}
