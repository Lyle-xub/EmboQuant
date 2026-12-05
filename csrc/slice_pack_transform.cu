#include "emboquant/api.h"
#include "emboquant/common.cuh"
#include "emboquant/hadamard_block.cuh"
#include "emboquant/slice_format.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <math_constants.h>
#include <type_traits>

namespace {

template<class T, int HadamardBlock = 0>
__global__ void pack_groups(const T *src, uint8_t *planes, half *scales,
                            half *neg_sz, uint8_t *palette, int32_t *status, int n, int k,
                            int first, int output_rows, float clip) {
    // One warp owns a QG128 group. Each lane owns four consecutive weights.
    const int groups = (k + 127) / 128;
    const int job = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (job >= output_rows * groups) return;
    const int g = job % groups, local_row = job / groups, row = first + local_row;
    const int col = 128 * g + (threadIdx.x % 32) * 4;
    float residual[4];
    bool finite = true;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float w = row < n && col + j < k ? float(src[size_t(local_row)*k + col+j]) : 0.f;
        finite &= isfinite(w);
        residual[j] = w;
    }
    if constexpr (HadamardBlock != 0) {
        emboquant::hadamard::fwht_lanes<HadamardBlock, 4>(residual, threadIdx.x & 31);
    }
    float lo = CUDART_INF_F, hi = -CUDART_INF_F;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        lo = fminf(lo, residual[j]);
        hi = fmaxf(hi, residual[j]);
    }
    for (int delta = 16; delta; delta /= 2) {
        lo = fminf(lo, __shfl_xor_sync(0xffffffff, lo, delta));
        hi = fmaxf(hi, __shfl_xor_sync(0xffffffff, hi, delta));
    }
    lo = __fmul_rn(lo, clip);
    hi = __fmul_rn(hi, clip);
    const float s = fminf(1e4f, fmaxf(1e-5f, (hi - lo) * 0.25f));
    const float z = fminf(1e4f, fmaxf(-1e4f, __fdiv_rn(-lo, s)));
    const half sh = __float2half_rn(s), offset = __float2half_rn(-s*z);
    const int invalid_input = __any_sync(0xffffffff, !finite);
    if ((threadIdx.x & 31) == 0) {
        const int flags = invalid_input | (int(!isfinite(float(offset))) << 1);
        if (flags && status) atomicOr(status, flags);
        const size_t idx = size_t(row)*groups + g;
        scales[idx] = sh;
        neg_sz[idx] = offset;
        const float base = __half2float(sh), bias = __half2float(offset);
        const float max_w = fmaxf(fabsf(fmaf(0.5f,base,bias)), fabsf(fmaf(3.5f,base,bias)));
        const __nv_fp8_e4m3 sf(fmaxf(max_w/6.f, 1.f/512.f));
        uint16_t lut = 0;
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            float w = fmaf(float(d) + 0.5f, base, bias);
            lut |= uint16_t(__nv_cvt_float_to_fp4(w / float(sf), __NV_E2M1, cudaRoundNearest)) << (4*d);
        }
        palette[3*idx] = uint8_t(lut);
        palette[3*idx+1] = uint8_t(lut >> 8);
        palette[3*idx+2] = sf.__x;
    }
    size_t dst = emboquant::plane_offset(row, col, groups);
    size_t stride = emboquant::plane_stride(n, groups);
    float step = s;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float zp = p == 0 ? z : 2.f;
        uint8_t byte = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float q = floorf(__fadd_rn(__fdiv_rn(residual[j], step), zp));
            int digit = int(fminf(3.f, fmaxf(0.f, q)));
            byte |= digit << (2*j);
            // Reference materializes its dequantized term before subtraction.
            residual[j] -= __fmul_rn(step, (float(digit)-zp) + 0.5f);
        }
        planes[p*stride + dst] = byte;
        step *= 0.25f;
    }
}

}  // namespace

extern "C" int ms_pack_transformed(const void *src, void *planes, void *scales, void *neg_sz,
                                   void *palette, int32_t *status, int n, int k, int first, int rows,
                                   int dtype, float clip, int hadamard_block, void *stream) {
    if (!src || !planes || !scales || !neg_sz || !palette || n <= 0 ||
        k <= 0 || first < 0 || rows < 1 || rows > n || first > n-rows || !(clip > 0 && clip <= 1) ||
        (hadamard_block != 0 && hadamard_block != 16 && hadamard_block != 32 && hadamard_block != 128) ||
        (hadamard_block != 0 && k % hadamard_block != 0))
        return cudaErrorInvalidValue;
    if (!emboquant::aligned(src, dtype == 0 ? 4 : 2) || !emboquant::aligned(status, 4) ||
        !emboquant::aligned(scales, 2) || !emboquant::aligned(neg_sz, 2))
        return cudaErrorInvalidValue;
    int count = rows + (first+rows == n ? (8-n%8)%8 : 0);
    int64_t jobs = int64_t(count) * ((int64_t(k)+127)/128);
    if (jobs > INT32_MAX-7) return cudaErrorInvalidValue;
    auto launch = [&](auto *input) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(input)>>;
        auto s = static_cast<cudaStream_t>(stream);
        const int blocks = int((jobs + 7) / 8);
        if (hadamard_block == 16)
            pack_groups<T, 16><<<blocks, 256, 0, s>>>(
                input, static_cast<uint8_t*>(planes), static_cast<half*>(scales),
                static_cast<half*>(neg_sz), static_cast<uint8_t*>(palette), status, n, k, first, count, clip);
        else if (hadamard_block == 32)
            pack_groups<T, 32><<<blocks, 256, 0, s>>>(
                input, static_cast<uint8_t*>(planes), static_cast<half*>(scales),
                static_cast<half*>(neg_sz), static_cast<uint8_t*>(palette), status, n, k, first, count, clip);
        else if (hadamard_block == 128)
            pack_groups<T, 128><<<blocks, 256, 0, s>>>(
                input, static_cast<uint8_t*>(planes), static_cast<half*>(scales),
                static_cast<half*>(neg_sz), static_cast<uint8_t*>(palette), status, n, k, first, count, clip);
        else
            pack_groups<T, 0><<<blocks, 256, 0, s>>>(
                input, static_cast<uint8_t*>(planes), static_cast<half*>(scales),
                static_cast<half*>(neg_sz), static_cast<uint8_t*>(palette), status, n, k, first, count, clip);
    };
    switch (dtype) {
    case 0: launch(static_cast<const float*>(src)); break;
    case 1: launch(static_cast<const half*>(src)); break;
    case 2: launch(static_cast<const __nv_bfloat16*>(src)); break;
    default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" int ms_pack_with_clip(const void *src, void *planes, void *scales, void *neg_sz,
                                 void *palette, int32_t *status, int n, int k, int first, int rows,
                                 int dtype, float clip, void *stream) {
    return ms_pack_transformed(src, planes, scales, neg_sz, palette, status, n, k, first, rows,
                               dtype, clip, 0, stream);
}

extern "C" int ms_pack(const void *src, void *planes, void *scales, void *neg_sz,
                       void *palette, int32_t *status, int n, int k, int first, int rows, int dtype,
                       void *stream) {
    // sigmoid(4) as evaluated in float32 by the reference quantizer.
    return ms_pack_with_clip(src, planes, scales, neg_sz, palette, status, n, k, first, rows,
                             dtype, 0.9820137619972229f, stream);
}
