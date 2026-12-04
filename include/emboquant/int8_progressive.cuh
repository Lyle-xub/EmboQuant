#pragma once

#include <cuda_runtime.h>

namespace emboquant::i8 {

// Each byte of plane[p] holds four consecutive base-4 digits. Transposing
// each local 4x4 K block in the producer allows four independent weights to
// occupy the four byte lanes of a single integer multiply-add.
template <int Planes, bool UseDigits = true>
__device__ __forceinline__ uint2 group_coefficients(float s, float offset, float inverse_row_scale) {
    if constexpr (Planes <= 2 && UseDigits) {
        unsigned steps = 0;
        int total = 0;
#pragma unroll
        for (int p = 0; p < Planes; ++p) {
            unsigned step = __float2int_rn(s * inverse_row_scale * (1.f / (1 << (2 * p))));
            total += step;
            steps |= step << (p * 8);
        }
        // All four prefix precisions have the same midpoint 2*s + offset.
        // Four spare signed-INT8 codes per side cover slope and offset rounding.
        unsigned base = __float2int_rn(fmaf(2.f * s + offset, inverse_row_scale, 128.f) - 1.5f * total);
        return make_uint2(steps, base * 0x01010101u);
    } else {
        unsigned range = __float2int_rn(s * 4.f * inverse_row_scale);
        unsigned bias = __float2int_rn((fmaf(inverse_row_scale, offset, 128.f) + .5f) * (1 << (2 * Planes)) +
                                       .5f * range);
        return make_uint2(range, bias * 0x10001u);
    }
}

__device__ __forceinline__ uint4 transpose_bytes(uint4 w) {
    unsigned a = __byte_perm(w.x, w.y, 0x5140), b = __byte_perm(w.z, w.w, 0x5140);
    unsigned c = __byte_perm(w.x, w.y, 0x7362), d = __byte_perm(w.z, w.w, 0x7362);
    return make_uint4(__byte_perm(a, b, 0x5410), __byte_perm(a, b, 0x7632), __byte_perm(c, d, 0x5410),
                      __byte_perm(c, d, 0x7632));
}

template <int Planes, bool UseDigits = true>
__device__ __forceinline__ uint4 decode_int8(const uint32_t (&planes)[Planes], uint2 coeff) {
    uint4 reg;
    auto* out = reinterpret_cast<uint32_t*>(&reg);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if constexpr (Planes <= 2 && UseDigits) {
            unsigned bytes = coeff.y;
#pragma unroll
            for (int p = 0; p < Planes; ++p)
                bytes += ((planes[p] >> (2 * j)) & 0x03030303u) * ((coeff.x >> (p * 8)) & 255u);
            out[j] = bytes ^ 0x80808080u;
        } else {
            // The higher widths need sub-byte affine precision. h*q + bias in
            // each u16 lane fits without carry, as the row endpoints map to ±124.
            unsigned q = 0;
#pragma unroll
            for (int p = 0; p < Planes; ++p) q = (q << 2) | ((planes[p] >> (2 * j)) & 0x03030303u);
            unsigned even = ((q & 0x00ff00ffu) * coeff.x + coeff.y) >> (Planes * 2);
            unsigned odd = (((q >> 8) & 0x00ff00ffu) * coeff.x + coeff.y) >> (Planes * 2);
            out[j] = __byte_perm(even, odd, 0x6240) ^ 0x80808080u;
        }
    }
    return reg;
}

}  // namespace emboquant::i8
