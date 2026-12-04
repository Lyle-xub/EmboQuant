#pragma once
#include "emboquant/api.h"
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

namespace emboquant::persistent {
// Ten cluster slots own a full tile each. The remaining six tiles have
// disjoint K slices. Each partial owns a padded 288-by-256 output tile.
struct StreamKTail {
    static constexpr int full_tiles = 10, tail_tiles = 6, slices = 3;
    static constexpr int cols = 256, rows = 288, tile_elements = rows * cols;
    static constexpr int compact_parts = 14;
    struct Job {
        int col, first, end, part;
    };
    template <bool Compact> __host__ __device__ static constexpr Job job(int id) {
        if (id < full_tiles)
            return {id, 0, 32, -1};
        const int t = id - full_tiles;
        if constexpr (Compact) {
            // In K256 chunks: A-D each get 6+10, E/F each get 4+3+9.
            // Four workers pick up another short job: their total is 9 or 10.
            if (t < 4)
                return {10 + t, 0, 12, 2 * t};
            if (t < 8)
                return {10 + t - 4, 12, 32, 2 * (t - 4) + 1};
            if (t < 10)
                return {14 + t - 8, 14, 32, 8 + 3 * (t - 8) + 2};
            const int tile = t & 1;
            return {14 + tile, t < 12 ? 0 : 8, t < 12 ? 8 : 14, 8 + 3 * tile + (t >= 12)};
        } else {
            const int slice = t / tail_tiles, tile = t % tail_tiles;
            return {full_tiles + tile, slice == 0 ? 0 : slice == 1 ? 12 : 22,
                    slice == 0 ? 12 : slice == 1 ? 22 : 32, tile * slices + slice};
        }
    }
    static constexpr uint64_t workspace_bytes(bool compact) {
        return compact ? uint64_t(compact_parts) * tile_elements * sizeof(__nv_bfloat16)
                       : uint64_t(tail_tiles) * slices * tile_elements * sizeof(float);
    }
    __host__ __device__ static constexpr bool supports(int m, int n, int k) {
        return m == 287 && n == (full_tiles + tail_tiles) * cols && k == 4096;
    }
};

int reduce_compact_tail(const MsGemm &g, cudaStream_t stream);
} // namespace emboquant::persistent
