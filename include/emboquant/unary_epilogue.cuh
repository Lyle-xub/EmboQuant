#pragma once

#include "emboquant/api.h"
#include <cuda_bf16.h>
#include <math.h>

namespace emboquant::unary_epilogue {

__device__ __forceinline__ float fast_tanh(float z) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(z));
    return t;
}

__device__ __forceinline__ float apply(float val, int activation) {
    if (!activation || activation == MS_EPILOGUE_BF16_RESIDUAL)
        return val;
    const float x = float(__float2bfloat16_rn(val));
    if (activation == MS_EPILOGUE_GELU_TANH) {
        const float z = 0.7978845608028654f * x * fmaf(0.044715f, x * x, 1.f);
        return 0.5f * x * (1.f + fast_tanh(z));
    }
    if (activation == 1)
        return 0.5f * x * erfcf(-x * 0.7071067811865475f);
    if (activation == 2)
        return x / (1.f + expf(-x));
    return val;
}

}  // namespace emboquant::unary_epilogue
