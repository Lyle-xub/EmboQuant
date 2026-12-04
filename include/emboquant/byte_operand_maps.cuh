#pragma once

#include "emboquant/api.h"

#include <cuda.h>
#include <cuda_runtime.h>

namespace emboquant {

// TMA streams the activation operand. Decode warps fetch the active planes
// directly into registers using the bank dimensions in MsGemm.
struct ByteOperandMaps {
    CUtensorMap x;
};

inline cudaError_t encode_byte_operands(ByteOperandMaps& maps, const MsGemm& g, int token_rows) {
    int kg = (g.k + 127) / 128;
    auto encode = [](CUtensorMap* map, const void* ptr, CUtensorMapDataType type, int x, int y, size_t stride,
                     int bx, int by, CUtensorMapSwizzle swizzle) {
        cuuint64_t dim[] = {cuuint64_t(x), cuuint64_t(y)}, strides[] = {stride};
        cuuint32_t box[] = {cuuint32_t(bx), cuuint32_t(by)}, steps[] = {1, 1};
        return cuTensorMapEncodeTiled(map, type, 2, const_cast<void*>(ptr), dim, strides, box, steps,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                                      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    };
    if (encode(&maps.x, g.fp8, CU_TENSOR_MAP_DATA_TYPE_UINT8, kg * 128, g.m, kg * 128, 128, token_rows,
               CU_TENSOR_MAP_SWIZZLE_128B) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    return cudaSuccess;
}
}  // namespace emboquant
