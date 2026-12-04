#pragma once
#include <cuda_runtime.h>

namespace emboquant::umma {
__device__ __forceinline__ uint32_t quantize_pair(float a, float b) {
    uint32_t v;
    asm(" { .reg .b8 x; cvt.rn.satfinite.e2m1x2.f32 x,%1,%2; cvt.u32.u8 %0,x; }"
        : "=r"(v) : "f"(b), "f"(a));
    return v;
}

// Each PRMT selector chooses a palette byte holding codes i and i+8.
// The top bit in each four-bit selector chooses the low or high nibble.
__device__ __forceinline__ uint32_t w4_codes(uint2 lut, uint32_t selectors) {
    uint32_t x = __byte_perm(lut.x, lut.y, selectors & 0x7777);
    uint32_t upper = __byte_perm(0, ~0u, (selectors >> 1) & 0x4444);
    return ((x & ~upper) | ((x >> 4) & upper)) & 0x0f0f0f0f;
}

template<int P> __device__ __forceinline__ uint2 decode16(
        const uint32_t *planes, int stride, float slope, float offset, uint2 lut) {
    uint32_t digits[P];
    #pragma unroll
    for (int p = 0; p < P; ++p) digits[p] = planes[p * stride];
    uint32_t words[2];
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        uint32_t word = 0;
        if constexpr (P == 1) {
            // Even and odd digits already occupy alternate bit pairs in each nibble.
            uint32_t d = digits[0] >> (16 * half);
            uint32_t even = __byte_perm(lut.x, lut.x, d & 0x3333);
            uint32_t odd = __byte_perm(lut.x, lut.x, (d >> 2) & 0x3333);
            word = even | (odd << 4);
        } else if constexpr (P == 2) {
            uint32_t hi = digits[0] >> (16 * half), lo = digits[1] >> (16 * half);
            uint32_t even = ((hi << 2) & 0xcccc) | (lo & 0x3333);
            uint32_t odd = (hi & 0xcccc) | ((lo >> 2) & 0x3333);
            word = w4_codes(lut, even) | (w4_codes(lut, odd) << 4);
        } else {
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                int q0 = 0, q1 = 0;
                #pragma unroll
                for (int p = 0; p < P; ++p) {
                    unsigned d = digits[p] >> (16 * half + pair * 4);
                    q0 = (q0 << 2) | (d & 3);
                    q1 = (q1 << 2) | ((d >> 2) & 3);
                }
                word |= quantize_pair(fmaf(slope, q0, offset), fmaf(slope, q1, offset)) << (8 * pair);
            }
        }
        words[half] = word;
    }
    return make_uint2(words[0], words[1]);
}

}  // namespace emboquant::umma
