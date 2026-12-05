#pragma once

#include <cuda_runtime.h>

namespace emboquant::hadamard {

__host__ __device__ __forceinline__ bool sign_negative(unsigned index) {
    return ((0x96696996u >> ((index * 7u + (index >> 5) * 13u) & 31u)) & 1u) != 0u;
}

template <int Block>
__host__ __device__ __forceinline__ constexpr float inv_sqrt_block() {
    static_assert(Block == 16 || Block == 32 || Block == 128);
    if constexpr (Block == 16)
        return 0.25f;
    if constexpr (Block == 32)
        return 0.1767766952966369f;
    return 0.08838834764831845f;
}

// Single-thread 16-point signed normalized FWHT (`x' = (x * D_s) * H_16 / 4`).
// Used in fused `gate_up` epilogues where one thread holds a full 16-channel block.
__device__ __forceinline__ void fwht16_thread(float (&x)[16]) {
    constexpr float norm = 0.25f;
#pragma unroll
    for (int j = 0; j < 16; ++j)
        x[j] *= sign_negative(unsigned(j)) ? -norm : norm;
#pragma unroll
    for (int d = 1; d < 16; d *= 2) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if ((j & d) == 0) {
                const float lo = x[j], hi = x[j + d];
                x[j] = lo + hi;
                x[j + d] = lo - hi;
            }
        }
    }
}

// Warp-subgroup signed normalized FWHT for `Values` (4 or 8) consecutive floats per lane.
template <int Block, int Values>
__device__ __forceinline__ void fwht_lanes(float (&x)[Values], int lane, unsigned mask = 0xffffffffu) {
    static_assert((Values == 4 || Values == 8) && (Block == 16 || Block == 32 || Block == 128));
    constexpr int lanes = Block / Values;
    constexpr float norm = inv_sqrt_block<Block>();
    const int first = (lane & (lanes - 1)) * Values;
#pragma unroll
    for (int j = 0; j < Values; ++j) {
        const unsigned i = unsigned(first + j);
        x[j] *= sign_negative(i) ? -norm : norm;
    }
#pragma unroll
    for (int d = 1; d < Values; d *= 2) {
#pragma unroll
        for (int j = 0; j < Values; ++j) {
            if ((j & d) == 0) {
                const float lo = x[j], hi = x[j + d];
                x[j] = lo + hi;
                x[j + d] = lo - hi;
            }
        }
    }
#pragma unroll
    for (int d = 1; d < lanes; d *= 2) {
#pragma unroll
        for (int j = 0; j < Values; ++j) {
            const float peer = __shfl_xor_sync(mask, x[j], d, lanes);
            x[j] = (lane & d) ? peer - x[j] : x[j] + peer;
        }
    }
}

__device__ __forceinline__ void apply_quad(float (&x)[4], int lane, int block, unsigned mask = 0xffffffffu) {
    if (block == 16)
        fwht_lanes<16, 4>(x, lane, mask);
    else if (block == 32)
        fwht_lanes<32, 4>(x, lane, mask);
    else if (block == 128)
        fwht_lanes<128, 4>(x, lane, mask);
}

__device__ __forceinline__ void apply_oct(float (&x)[8], int lane, int block, unsigned mask = 0xffffffffu) {
    if (block == 16)
        fwht_lanes<16, 8>(x, lane, mask);
    else if (block == 32)
        fwht_lanes<32, 8>(x, lane, mask);
    else if (block == 128)
        fwht_lanes<128, 8>(x, lane, mask);
}

}  // namespace emboquant::hadamard
