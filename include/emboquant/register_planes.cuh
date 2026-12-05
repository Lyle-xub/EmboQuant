#pragma once

#include <cuda_runtime.h>
#include "emboquant/api.h"
#include "emboquant/slice_format.cuh"

namespace emboquant {

// Each word holds K16 from one row. Adjacent words address adjacent rows
// within the same physical eight-row stripe, including the padded N tail.
template <int P> struct PlanePair {
    uint2 words[P];

    __device__ __forceinline__ void load(const MsGemm& g, int n0, int pair, int kg, int groups) {
        const int row_tile = n0 / 8 + pair / 32;
        const int tiles = (g.n + 7) / 8;
        const int plane_tiles = ((g.plane_rows > 0 ? g.plane_rows : g.n) + 7) / 8;
        const size_t stride = size_t(plane_tiles) * groups * 32;
        const size_t offset = (size_t(row_tile) * groups + kg) * 32 + pair % 32;
#pragma unroll
        for (int p = 0; p < P; ++p) {
            uint2 v{};
            if (row_tile < tiles) {
                const auto* src = static_cast<const uint2*>(g.planes) + p * stride + offset;
                asm volatile("ld.global.nc.v2.u32 {%0,%1},[%2];"
                             : "=r"(v.x), "=r"(v.y) : "l"(src));
            }
            words[p] = v;
        }
    }
};

}  // namespace emboquant
