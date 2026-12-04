#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace emboquant::reuse {
using bf16 = __nv_bfloat16;

__device__ inline float cached(const void *src, const float *scales, int row, int i) {
    if (!scales)
        return __bfloat162float(static_cast<const bf16 *>(src)[i]);
    return float(static_cast<const __nv_fp8_e4m3 *>(src)[i]) * scales[row];
}
} // namespace emboquant::reuse
