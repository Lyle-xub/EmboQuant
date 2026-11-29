// Adapt FlashRT's skinny consumers to MoBiQuant's row-scaled operands.
#include "fp4/nvfp4_skinny_common.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
using bf = __nv_bfloat16;
using flash_rt::nvfp4_skinny::launch_ex;
using flash_rt::nvfp4_skinny::pdl_prologue;
using flash_rt::nvfp4_skinny::quant_quad4;

__device__ float reduce_partial(const float* partials, int offset, int elements, int splits) {
    float value = 0.f;
    for (int s = 0; s < splits; ++s) value += partials[size_t(s) * elements + offset];
    return value;
}

__device__ float rounded(float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

__global__ void w4_qkv_sum_rope(const float* partials, const float* row_scale, const float* weight_scale,
                                const bf* rope, bf* q, bf* k, bf* v, const int* devpos, int rows, int splits) {
    pdl_prologue();
    constexpr int q_dim = 2048, kv_dim = 256, width = q_dim + 2 * kv_dim;
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (2 * pair >= rows * width) return;
    const int row = (2 * pair) / width, col = (2 * pair) % width;
    const int kv_row = row + (devpos ? *devpos : 0);
    const float alpha = row_scale[row] * *weight_scale;
    const float x = rounded(reduce_partial(partials, 2 * pair, rows * width, splits) * alpha);
    const float y = rounded(reduce_partial(partials, 2 * pair + 1, rows * width, splits) * alpha);
    if (col < q_dim + kv_dim) {
        const bf* angle = rope + row * kv_dim + col % kv_dim;
        const float c = __bfloat162float(angle[0]), s = __bfloat162float(angle[1]);
        bf* target = col < q_dim ? q + row * q_dim + col : k + kv_row * kv_dim + col - q_dim;
        *reinterpret_cast<__nv_bfloat162*>(target) = __floats2bfloat162_rn(x*c-y*s, y*c+x*s);
    } else {
        bf* target = v + kv_row * kv_dim + col - q_dim - kv_dim;
        *reinterpret_cast<__nv_bfloat162*>(target) = __floats2bfloat162_rn(x,y);
    }
}

template<bool FP8 = false>
__global__ void w4_geglu_calibrated(const float* partials, const float* row_scale, const float* weight_scale,
                                   const float* calibrated, uint8_t* packet, uint8_t* local, int splits) {
    pdl_prologue();
    constexpr int rows = 10, hidden = 4096, width = 2 * hidden;
    const int index = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const int row = index / hidden, col = index % hidden;
    const int offset = row * width + col;
    const float alpha = row_scale[row] * *weight_scale, inverse = 1.f / *calibrated;
    float output[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float gate = rounded(reduce_partial(partials, offset + j, rows * width, splits) * alpha);
        const float up = rounded(reduce_partial(partials, offset + hidden + j, rows * width, splits) * alpha);
        const float gelu = gate / (1.f + expf(-1.5957691216057308f * gate * (1.f + .044715f * gate * gate)));
        output[j] = rounded(gelu * up) * inverse;
    }
    if constexpr (FP8) {
        uint16_t lo, hi;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(output[0]), "f"(output[1]));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(output[2]), "f"(output[3]));
        reinterpret_cast<uint32_t*>(packet)[index/4] = uint32_t(lo) | (uint32_t(hi) << 16);
    } else {
        quant_quad4(output[0], output[1], output[2], output[3], packet + index/2, local + index/16, (col % 16) == 0);
    }
}

__global__ void w4_residual_scalar(const float* partials, const float* scale, const float* weight_scale,
                                  bf* residual, const bf* gate, int count, int splits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float value = reduce_partial(partials, i, count, splits) * (*scale * *weight_scale);
    residual[i] = __float2bfloat16_rn(__bfloat162float(residual[i]) + rounded(value) * __bfloat162float(gate[i]));
}

__global__ void capture_peak(const bf* x, float* peak, int count) {
    unsigned mx = 0;
    for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < count; i += gridDim.x * blockDim.x) {
        mx = max(mx, __float_as_uint(fabsf(__bfloat162float(x[i]))));
    }
    mx = __reduce_max_sync(0xffffffffu, mx);
    __shared__ unsigned warps[8];
    if ((threadIdx.x % 32) == 0) warps[threadIdx.x / 32] = mx;
    __syncthreads();
    if (threadIdx.x < 32) {
        mx = __reduce_max_sync(0xffffffffu, threadIdx.x < 8 ? warps[threadIdx.x] : 0u);
        if (threadIdx.x == 0) atomicMax(reinterpret_cast<unsigned*>(peak), mx);
    }
}
}  // namespace

extern "C" int pi05_chain_rope(const float* parts, const float* a, const float* w, const bf* rope,
                               bf* q, bf* k, bf* v, const int* pos, int rows, int splits, cudaStream_t stream) {
    return launch_ex(reinterpret_cast<const void*>(w4_qkv_sum_rope), dim3((rows*1280+255)/256), dim3(256),
                     stream, true, parts, a, w, rope, q, k, v, pos, rows, splits);
}

extern "C" int pi05_chain_geglu(const float* parts, const float* a, const float* w, const float* g,
                                uint8_t* packet, uint8_t* local, int splits, cudaStream_t stream) {
    return launch_ex(reinterpret_cast<const void*>(w4_geglu_calibrated<false>), dim3(40), dim3(256),
                     stream, true, parts, a, w, g, packet, local, splits);
}

extern "C" int pi05_fp8_geglu(const float* parts, const float* a, const float* w, const float* g,
                               uint8_t* packet, uint8_t* local, int splits, cudaStream_t stream) {
    return launch_ex(reinterpret_cast<const void*>(w4_geglu_calibrated<true>), dim3(40), dim3(256),
                     stream, true, parts, a, w, g, packet, local, splits);
}

extern "C" int pi05_chain_residual(const float* parts, const float* a, const float* w, bf* out,
                                   const bf* gate, int count, int splits, cudaStream_t stream) {
    w4_residual_scalar<<<(count+255)/256,256,0,stream>>>(parts,a,w,out,gate,count,splits);
    return cudaGetLastError();
}

extern "C" int pi05_chain_peak(const bf* x, float* out, int count, cudaStream_t stream) {
    capture_peak<<<32,256,0,stream>>>(x,out,count);
    return cudaGetLastError();
}
