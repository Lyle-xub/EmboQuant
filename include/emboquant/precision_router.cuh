#pragma once

#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>

namespace emboquant {

__device__ __forceinline__ int select_precision(float rms, float peak, const float *thresholds,
                                               const int *override_bits, int min_bits,
                                               const float *crest_weight) {
    const int forced = override_bits ? *override_bits : 0;
    if (forced == 2 || forced == 4 || forced == 6 || forced == 8) return forced;
    const float crest = rms > 0.f ? peak / rms : 0.f;
    const float score = fmaf(crest_weight ? *crest_weight : 1.f, crest, rms);
    const int bits = 2 + 2 * ((score > thresholds[0]) + (score > thresholds[1]) + (score > thresholds[2]));
    return max(bits, max(min_bits, -forced));
}

// Blackwell scale-factor atom: contiguous four scale columns per row, then
// four interleaved 32-row groups; 128 rows x 4 scale columns = 512 bytes.
__host__ __device__ inline size_t sfa_offset(int row, int scale_col, int k_pad) {
    const size_t atom = size_t(row / 128) * (k_pad / 64) + scale_col / 4;
    return atom * 512 + (row % 32) * 16 + (row % 128 / 32) * 4 + scale_col % 4;
}

// Word address of four consecutive row elements in the warp's m16n8k32
// A operand. Each lane consumes four such words in a single uint4 load.
__host__ __device__ inline size_t fp8_fragment_word(int row, int col, int k_pad) {
    size_t tile = size_t(row / 16) * (k_pad / 32) + col / 32;
    int lane = (row % 8) * 4 + col % 16 / 4;
    int reg = (col % 32 / 16) * 2 + row % 16 / 8;
    return (tile * 32 + lane) * 4 + reg;
}

__device__ inline unsigned fp4_pair(float even, float odd) {
    // CUDA 13 lowers this intrinsic to cvt.rn.satfinite.e2m1x2.f32 on SM110a.
    return __nv_cvt_float2_to_fp4x2(make_float2(even, odd), __NV_E2M1, cudaRoundNearest);
}

__device__ inline unsigned short fp8_pair(float even, float odd) {
    unsigned short code;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;"
        : "=h"(code) : "f"(even), "f"(odd));
    return code;
}

}  // namespace emboquant
