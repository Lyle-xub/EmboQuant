#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int threads = 128;
constexpr int max_blocks = 768;

// Words use the original QG128 ordinal order, with the high 2-bit plane first.
__device__ __forceinline__ float affine(int ordinal, int depth, float scale, float center) {
    const float unit = 1.f / (1u << (2 * (depth - 1)));
    const float code = ordinal * unit - (2.f - 0.5f * unit);
    return __bfloat162float(__float2bfloat16_rn(fmaf(code, scale, center)));
}

__global__ void measure_peaks(const unsigned* words, const __nv_bfloat16* scales,
                              const __nv_bfloat16* centers, unsigned* peaks, int word_count) {
    float local[4] = {};
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < word_count;
         index += gridDim.x * blockDim.x) {
        const float scale = __bfloat162float(scales[index / 8]);
        const float center = __bfloat162float(centers[index / 8]);
        unsigned planes[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) planes[p] = words[p * word_count + index];
        #pragma unroll
        for (int v = 0; v < 16; ++v) {
            int ordinal = 0;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                ordinal = 4 * ordinal + ((planes[p] >> (2 * v)) & 3u);
                local[p] = fmaxf(local[p], fabsf(affine(ordinal, p + 1, scale, center)));
            }
        }
    }
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        for (int offset = 16; offset; offset /= 2)
            local[p] = fmaxf(local[p], __shfl_down_sync(0xffffffffu, local[p], offset));
        if (threadIdx.x % 32 == 0) atomicMax(peaks + p, __float_as_uint(local[p]));
    }
}

__global__ void peaks_to_gains(float* gains) {
    const int p = threadIdx.x;
    // The RTX loader computes torch peak / Python scalar 448, which uses
    // multiplication by the rounded reciprocal in the CUDA TensorIterator.
    gains[p] = fmaxf(gains[p], 1.e-9f) * (1.f / 448.f);
}

// Mark the transition before packing. A single CUDA stream owns all buffers.
__global__ void select_weight(const int* bits, const float* gains, int* previous, int* refresh,
                              float* alpha) {
    const int width = *bits;
    if (width != 2 && width != 4 && width != 6 && width != 8) {
        asm("trap;");
        return;
    }
    *refresh = !previous || *previous != width;
    if (previous) *previous = width;
    *alpha *= gains[width / 2 - 1];
}

template<int Depth>
__device__ void pack(const unsigned* words, const __nv_bfloat16* scales,
                     const __nv_bfloat16* centers, uint4* output, int word_count, float gain) {
    const float inv_gain = 1.f / gain;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < word_count;
         index += gridDim.x * blockDim.x) {
        const float scale = __bfloat162float(scales[index / 8]);
        const float center = __bfloat162float(centers[index / 8]);
        unsigned planes[Depth];
        #pragma unroll
        for (int p = 0; p < Depth; ++p) planes[p] = words[p * word_count + index];
        unsigned result[4] = {};
        #pragma unroll
        for (int pair = 0; pair < 8; ++pair) {
            int a = 0, b = 0;
            #pragma unroll
            for (int p = 0; p < Depth; ++p) {
                a = a * 4 + (planes[p] & 3u);
                b = b * 4 + ((planes[p] >> 2) & 3u);
                planes[p] >>= 4;
            }
            const float2 v = make_float2(affine(a, Depth, scale, center) * inv_gain,
                                         affine(b, Depth, scale, center) * inv_gain);
            const unsigned encoded = __nv_cvt_float2_to_fp8x2(v, __NV_SATFINITE, __NV_E4M3);
            result[pair / 2] |= encoded << (16 * (pair % 2));
        }
        output[index] = make_uint4(result[0], result[1], result[2], result[3]);
    }
}

__global__ void cogact_live_qg128_to_e4m3(const unsigned* words, const __nv_bfloat16* scales,
    const __nv_bfloat16* centers, const float* gains, const int* bits, const int* refresh,
    uint4* output, int* executed, int count) {
    if (blockIdx.x == 0 && threadIdx.x == 0) *executed = *bits;
    if (!*refresh) return;
    switch (*bits) {
        case 2: pack<1>(words, scales, centers, output, count, gains[0]); break;
        case 4: pack<2>(words, scales, centers, output, count, gains[1]); break;
        case 6: pack<3>(words, scales, centers, output, count, gains[2]); break;
        case 8: pack<4>(words, scales, centers, output, count, gains[3]); break;
    }
}

int blocks(int count) {
    const int requested = (count - 1) / threads + 1;
    return requested < max_blocks ? requested : max_blocks;
}
}  // namespace

extern "C" int live_qg128_gains(const unsigned* words, const __nv_bfloat16* scales,
                                const __nv_bfloat16* centers, float* gains, int count,
                                cudaStream_t stream) {
    if (!words || !scales || !centers || !gains || count <= 0) return cudaErrorInvalidValue;
    const cudaError_t status = cudaMemsetAsync(gains, 0, 4 * sizeof(float), stream);
    if (status != cudaSuccess) return status;
    measure_peaks<<<blocks(count), threads, 0, stream>>>(words, scales, centers,
        reinterpret_cast<unsigned*>(gains), count);
    peaks_to_gains<<<1, 4, 0, stream>>>(gains);
    return cudaPeekAtLastError();
}

extern "C" int live_qg128_encode(const unsigned* words, const __nv_bfloat16* scales,
    const __nv_bfloat16* centers, const float* gains, const int* bits, int* previous,
    int* refresh, uint4* output, float* alpha, int* executed, int count, cudaStream_t stream) {
    if (!words || !scales || !centers || !gains || !bits || !refresh || !output || !alpha || !executed || count <= 0)
        return cudaErrorInvalidValue;
    select_weight<<<1, 1, 0, stream>>>(bits, gains, previous, refresh, alpha);
    cogact_live_qg128_to_e4m3<<<blocks(count), threads, 0, stream>>>(words, scales, centers,
        gains, bits, refresh, output, executed, count);
    return cudaPeekAtLastError();
}
