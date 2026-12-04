// Progressive register transform for Humming's S2R -> MMA pipeline.
// The common coordinate permutation puts eight logical weights in each
// lane's uint16, even and odd selectors occupying alternate half-nibbles.
#pragma once
#include <humming/utils/base.cuh>
namespace humming::progressive {
CUDA_INLINE uint32_t byte_lanes(uint32_t nibbles) {
    nibbles = (nibbles | (nibbles << 8)) & 0x00ff00ff;
    return (nibbles | (nibbles << 4)) & 0x0f0f0f0f;
}

template<int P> CUDA_INLINE uint2 prefix(const uint8_t* src, size_t stride) {
    uint32_t v = *reinterpret_cast<const uint16_t*>(src);
    uint32_t even = v & 0x3333, odd = (v >> 2) & 0x3333;
    if constexpr (P == 1) {
        return make_uint2(__byte_perm(0x03020100, 0, even), __byte_perm(0x03020100, 0, odd));
    } else {
        v = *reinterpret_cast<const uint16_t*>(src + stride);
        even = byte_lanes((even << 2) | (v & 0x3333));
        odd = byte_lanes((odd << 2) | ((v >> 2) & 0x3333));
        #pragma unroll
        for (int p = 2; p < P; ++p) {
            v = *reinterpret_cast<const uint16_t*>(src + p*stride);
            even = (even << 2) | __byte_perm(0x03020100, 0, v & 0x3333);
            odd = (odd << 2) | __byte_perm(0x03020100, 0, (v >> 2) & 0x3333);
        }
        return make_uint2(even, odd);
    }
}
}  // namespace humming::progressive
