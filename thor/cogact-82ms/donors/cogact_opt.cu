#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int Columns = 64;
constexpr int Words = 4;
constexpr int PartialCount = 128;

__device__ __forceinline__ float swish(float x) {
    return x / (1.f + expf(-x));
}

__global__ void cogact_bf16_swiglu(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int n, int h) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        const int gate = i + (i / h) * h;
        const __nv_bfloat16 activated = __float2bfloat16_rn(swish(__bfloat162float(gate_up[gate])));
        out[i] = __float2bfloat16_rn(__bfloat162float(activated) * __bfloat162float(gate_up[gate + h]));
    }
}

__device__ __forceinline__ unsigned unpack_word(const unsigned* fragment, int row) {
    const int chunk = row / 16;
    const int field = 4 * (chunk % 2) + 2 * ((row / 8) % 2);
    const int lane = (row % 8) * 4;
    unsigned value = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto source = fragment[2 * (lane + i) + chunk / 2];
        const auto pair0 = ((source >> (2 * field)) & 3u) | (((source >> (2 * (field + 8))) & 3u) << 2);
        const auto pair1 = ((source >> (2 * (field + 1))) & 3u) | (((source >> (2 * (field + 9))) & 3u) << 2);
        value |= (pair0 << (4 * i)) | (pair1 << (16 + 4 * i));
    }
    return value;
}

// Load the original full W8 Fragment bank in coalesced two-word lanes.
// Produce the selected W8 affine values in E4M3 for a native GEMM operand.
__global__ void cog_w8_materialize(const unsigned* source, const __nv_bfloat16* scales,
                                   const __nv_bfloat16* centers, uint4* packed, int n, int kw_count,
                                   float reciprocal) {
    __shared__ unsigned input[Words][4][Columns];
    __shared__ uint4 output[Columns][Words + 1];
    const int lane = threadIdx.x % 32, local_k = threadIdx.x / 32;
    const int kw = blockIdx.y * Words + local_k, row0 = blockIdx.x * Columns;
    if (kw < kw_count) {
        const int span = n * kw_count;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int index = span * p + kw * n + row0 + 2 * lane;
            input[local_k][p][2 * lane] = source[index];
            input[local_k][p][2 * lane + 1] = source[index + 1];
        }
        __syncwarp();
        for (int sub = 0; sub < 2; ++sub) {
            const int row = lane + 32 * sub;
            unsigned words[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) words[p] = unpack_word(input[local_k][p], row);
            const int si = kw / 8 * n + row0 + (row % 8) * 8 + row / 8;
            const auto s = __bfloat162bfloat162(scales[si]), z = __bfloat162bfloat162(centers[si]);
            unsigned result[4] = {};
            #pragma unroll
            for (int pair = 0; pair < 8; ++pair) {
                unsigned q0 = 0, q1 = 0;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    q0 = (q0 << 2) | (words[p] & 3u);
                    q1 = (q1 << 2) | ((words[p] >> 2) & 3u);
                    words[p] >>= 4;
                }
                const auto digits = __floats2bfloat162_rn(q0 * .015625f - 1.9921875f, q1 * .015625f - 1.9921875f);
                const auto affine = __hfma2(digits, s, z);
                auto bytes = __nv_cvt_float2_to_fp8x2(
                    make_float2(__bfloat162float(affine.x) * reciprocal, __bfloat162float(affine.y) * reciprocal),
                    __NV_SATFINITE, __NV_E4M3);
                result[pair / 2] |= unsigned(bytes) << ((pair % 2) * 16);
            }
            output[row][local_k] = make_uint4(result[0], result[1], result[2], result[3]);
        }
    }
    __syncthreads();
    const int out_k = threadIdx.x % Words;
    const int out_kw = blockIdx.y * Words + out_k;
    if (out_kw < kw_count) {
        for (int sub = 0; sub < 2; ++sub) {
            const int local = threadIdx.x / Words + 32 * sub;
            packed[(row0 + local) * kw_count + out_kw] = output[local][out_k];
        }
    }
}

template<bool Gated>
__device__ __forceinline__ float operand(const void* input, int i, int width) {
    if constexpr (!Gated) {
        return __bfloat162float(static_cast<const __nv_bfloat16*>(input)[i]);
    } else {
        auto merged = static_cast<const half*>(input);
        int gate = i + (i / width) * width;
        return swish(__half2float(merged[gate])) * __half2float(merged[gate + width]);
    }
}

__device__ __forceinline__ float warp_max(float value) {
    for (int offset = 16; offset; offset /= 2) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
    return value;
}

template <bool Gated>
__global__ void cogact_fp8_peaks(const void* input, float* partial, int size, int width) {
    __shared__ float warp[8];
    float best = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x) {
        best = fmaxf(best, fabsf(operand<Gated>(input, i, width)));
    }
    best = warp_max(best);
    if (threadIdx.x % 32 == 0) warp[threadIdx.x / 32] = best;
    __syncthreads();
    if (threadIdx.x < 32) {
        const float peak = warp_max(threadIdx.x < 8 ? warp[threadIdx.x] : 0.f);
        if (threadIdx.x == 0) partial[blockIdx.x] = peak;
    }
}

template <bool Gated>
__global__ void cogact_fp8_activation(const void* input, const float* partial, uint16_t* output,
                                     float* gemm_alpha, int size, int width, float weight_gain) {
    __shared__ float reciprocal;
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        const float peak = warp_max(fmaxf(fmaxf(partial[lane], partial[lane + 32]),
                                          fmaxf(partial[lane + 64], partial[lane + 96])));
        if (lane == 0) {
            const float scale = fmaxf(peak / 448.f, 1.e-9f);
            reciprocal = 1.f / scale;
            if (blockIdx.x == 0) *gemm_alpha = scale * weight_gain;
        }
    }
    __syncthreads();
    for (int i = 2 * (blockIdx.x * blockDim.x + threadIdx.x); i < size; i += 2 * blockDim.x * gridDim.x) {
        float2 v = make_float2(operand<Gated>(input, i, width) * reciprocal,
                               operand<Gated>(input, i + 1, width) * reciprocal);
        output[i / 2] = __nv_cvt_float2_to_fp8x2(v, __NV_SATFINITE, __NV_E4M3);
    }
}
}  // namespace

extern "C" int thor_cog_swiglu_bf16(const void* gate, void* out, int m, int h, cudaStream_t stream) {
    if (!gate || !out || m <= 0 || h <= 0) return cudaErrorInvalidValue;
    cogact_bf16_swiglu<<<384, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(gate),
                                               static_cast<__nv_bfloat16*>(out), m * h, h);
    return cudaPeekAtLastError();
}

extern "C" int thor_cog_w8_unpack(const void* words, const void* scale, const void* center, void* packed,
                                  int n, int k, float gain, cudaStream_t stream) {
    if (!words || !scale || !center || !packed || n <= 0 || n % Columns || k <= 0 || k % 128 || !(gain > 0.f))
        return cudaErrorInvalidValue;
    cog_w8_materialize<<<dim3(n / Columns, k / 16 / Words), 32 * Words, 0, stream>>>(
        static_cast<const unsigned*>(words), static_cast<const __nv_bfloat16*>(scale),
        static_cast<const __nv_bfloat16*>(center), static_cast<uint4*>(packed), n, k / 16, 1.f / gain);
    return cudaPeekAtLastError();
}

extern "C" int thor_cog_fp8_quant(const void* input, void* output, float* partial, float* alpha,
                                  int m, int width, float weight_gain, int gated, cudaStream_t stream) {
    if (!input || !output || !partial || !alpha || m <= 0 || width <= 0 || width % 2 || gated < 0 || gated > 1)
        return cudaErrorInvalidValue;
    const int size = m * width;
    if (gated) {
        cogact_fp8_peaks<true><<<PartialCount, 256, 0, stream>>>(input, partial, size, width);
        cogact_fp8_activation<true><<<PartialCount, 256, 0, stream>>>(
            input, partial, static_cast<uint16_t*>(output), alpha, size, width, weight_gain);
    } else {
        cogact_fp8_peaks<false><<<PartialCount, 256, 0, stream>>>(input, partial, size, width);
        cogact_fp8_activation<false><<<PartialCount, 256, 0, stream>>>(
            input, partial, static_cast<uint16_t*>(output), alpha, size, width, weight_gain);
    }
    return cudaPeekAtLastError();
}
