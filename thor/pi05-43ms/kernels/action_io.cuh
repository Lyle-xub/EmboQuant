#pragma once

#include <cuda_fp8.h>

namespace action_io {

__device__ __forceinline__ __nv_bfloat162 decode_pair(unsigned packed, float scale) {
    const half2 fp16(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed), __NV_E4M3));
    const float2 fp32 = __half22float2(fp16);
    return __floats2bfloat162_rn(fp32.x * scale, fp32.y * scale);
}

// Match decode_action_fp8 before the baseline ldmatrix. The valid rows and K
// splits are the same; the six extra MMA rows remain zero.
__device__ __forceinline__ void stage_e4m3(
    const void* input, __nv_bfloat16* tile, int k, int first, int chunk, int pitch,
    float scale, int thread_count, int rows
) {
    const auto* bytes = static_cast<const unsigned char*>(input);
    auto* pairs = reinterpret_cast<__nv_bfloat162*>(tile);
    for (int i = threadIdx.x; i < 16 * (chunk / 4); i += thread_count) {
        const int row = i / (chunk / 4);
        const int col = 4 * (i % (chunk / 4));
        const unsigned data = row < rows
            ? __ldg(reinterpret_cast<const unsigned*>(bytes + row * k + first * 128 + col))
            : 0;
        const int offset = (row * pitch + col) / 2;
        pairs[offset] = row < rows ? decode_pair(data, scale) : __floats2bfloat162_rn(0.f, 0.f);
        pairs[offset + 1] = row < rows ? decode_pair(data >> 16, scale) : __floats2bfloat162_rn(0.f, 0.f);
    }
}

__device__ __forceinline__ void store_fp16(void* output, int pos, float lo, float hi) {
    const float2 rounded = __bfloat1622float2(__floats2bfloat162_rn(lo, hi));
    static_cast<half2*>(output)[pos / 2] = __floats2half2_rn(rounded.x, rounded.y);
}

}  // namespace action_io
