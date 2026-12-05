#pragma once

#include <cstddef>
#include <cuda_runtime.h>

namespace emboquant {

// Each 8N x 128K tile holds eight 32-byte stripes. A stripe interleaves
// eight rows of sixteen consecutive weights each (four bytes per row).
__host__ __device__ inline size_t plane_offset(int row, int k, int groups) {
    return (size_t(row / 8) * groups + k / 128) * 256
         + (k % 128) / 16 * 32 + (row % 8) * 4 + (k % 16) / 4;
}

__host__ __device__ inline int effective_plane_rows(int n, int plane_rows) {
    return plane_rows > 0 ? plane_rows : n;
}

__host__ __device__ inline size_t plane_stride(int n, int groups) {
    return size_t((n + 7) / 8) * groups * 256;
}

}  // namespace emboquant
