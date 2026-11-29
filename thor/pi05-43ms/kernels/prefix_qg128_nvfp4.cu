#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cute/tensor.hpp"

// Reuse the previous exact D E4M3 decoder in registers. The wrapper remains
// internal to this binary so the existing E4M3 library and ABI are unchanged.
#define thor_qg128_nk_window thor_qg128_nk_window_reference_inside_fp4
#include "pack_nk_window.cu"
#undef thor_qg128_nk_window

namespace {
// FlashRT's weight quantizer chooses the lower magnitude on a midpoint.
__device__ __forceinline__ unsigned e2m1(float x) {
  const float ax = fabsf(x);
  const unsigned mag = ax > 0.25f ? (ax > 0.75f ? (ax > 1.25f ?
      (ax > 1.75f ? (ax > 2.5f ? (ax > 3.5f ? (ax > 5.0f ? 7 : 6) : 5) : 4) : 3) : 2) : 1) : 0;
  // The reference uses lower-bin ordered comparisons: NaN selects magnitude 7.
  return (x < 0.0f ? 8u : 0u) | (isnan(x) ? 7u : mag);
}

__device__ __forceinline__ float from_e4m3(unsigned code, float gain) {
  __nv_fp8_e4m3 byte;
  byte.__x = static_cast<unsigned char>(code);
  return __half2float(__float2half_rn(static_cast<float>(byte) * gain));
}

#ifdef THOR_NVFP4_TWO_BIT_PALETTE
__device__ __forceinline__ unsigned contract_nibbles(unsigned x) {
  return (x & 0x000fu) | ((x >> 4) & 0x00f0u) | ((x >> 8) & 0x0f00u) | ((x >> 12) & 0xf000u);
}

__device__ __forceinline__ uint2 quantize_two_bit(unsigned source, __nv_bfloat162 scale,
    __nv_bfloat162 center, float gain, float inv_gain, uint8_t& scale_byte) {
  const unsigned palette = nk::pair_fp8<1>(0, 1, scale, center, inv_gain) |
                           (nk::pair_fp8<1>(2, 3, scale, center, inv_gain) << 16);
  constexpr unsigned mask = 0x55555555u;
  const unsigned low = source & mask;
  const unsigned high = (source >> 1) & mask;
  const unsigned present[4] = {~(low | high) & mask, low & ~high, high & ~low, high & low};
  float values[4];
  float amax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    values[i] = from_e4m3(palette >> (8*i), gain);
    amax = fmaxf(amax, present[i] ? fabsf(values[i]) : 0.0f);
  }
  const __nv_fp8_e4m3 block_scale(fmaxf(amax / 6.0f, 1.0e-12f));
  scale_byte = block_scale.__x;
  const float inv_sf = 1.0f / static_cast<float>(block_scale);
  unsigned nibble_palette = 0;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    nibble_palette |= e2m1(values[i] * inv_sf) << (8*i);
  }
  unsigned results[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned bytes = __byte_perm(nibble_palette, 0, nk::expand_selectors(source >> (8*i)));
    results[i] = contract_nibbles(bytes);
  }
  return make_uint2(results[0] | (results[1] << 16), results[2] | (results[3] << 16));
}
#endif

template<int Depth, class ScaleLayout>
__global__ void qg128_nvfp4_sfb(const unsigned* planes, const __nv_bfloat16* scales,
                                const __nv_bfloat16* centers, const float* gain_ptr,
                                uint2* packed, uint8_t* sfb, ScaleLayout sf_layout,
                                int words_per_row, int count, int start) {
  const float gain = *gain_ptr;
  const float inv_gain = 1.0f / gain;
  const int row = blockIdx.y;
  const int first = row * words_per_row + start;
  for (int w = blockIdx.x * blockDim.x + threadIdx.x; w < words_per_row;
       w += gridDim.x * blockDim.x) {
    const int source = first + w;
    const auto scale = __bfloat162bfloat162(scales[source / 8]);
    const auto center = __bfloat162bfloat162(centers[source / 8]);
#ifdef THOR_NVFP4_TWO_BIT_PALETTE
    if constexpr (Depth == 1) {
      uint8_t scale_byte;
      packed[row * words_per_row + w] = quantize_two_bit(planes[source], scale, center, gain, inv_gain, scale_byte);
      sfb[sf_layout(row, w * 16, 0)] = scale_byte;
      continue;
    }
#endif
    const auto decoded = nk::decode<Depth>(planes, source, count, scale, center, inv_gain);
    const unsigned bytes[4] = {decoded.x, decoded.y, decoded.z, decoded.w};
    float values[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      values[i] = from_e4m3(bytes[i / 4] >> (8 * (i % 4)), gain);
      amax = fmaxf(amax, fabsf(values[i]));
    }
    const __nv_fp8_e4m3 block_scale(fmaxf(amax / 6.0f, 1.0e-12f));
    sfb[sf_layout(row, w * 16, 0)] = block_scale.__x;
    const float inv_sf = 1.0f / static_cast<float>(block_scale);

    unsigned lo = 0;
    unsigned hi = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      lo |= e2m1(values[i] * inv_sf) << (4 * i);
      hi |= e2m1(values[8 + i] * inv_sf) << (4 * i);
    }
    packed[row * words_per_row + w] = make_uint2(lo, hi);
  }
}
}

extern "C" int thor_qg128_to_nvfp4(const unsigned* planes, const __nv_bfloat16* scales,
    const __nv_bfloat16* centers, const float* gain, uint2* packed, uint8_t* sfb,
    int n, int k, int bits, int start_row, int rows, cudaStream_t stream) {
  if (!planes || !scales || !centers || !gain || !packed || !sfb || n <= 0 || k <= 0 ||
      k % 128 || start_row < 0 || rows <= 0 || rows > n || start_row > n - rows || rows % 128) {
    return cudaErrorInvalidValue;
  }
  using Scale = cutlass::detail::Sm1xxBlockScaledConfig<16>;
  const auto layout = Scale::tile_atom_to_shape_SFB(cute::make_shape(1, rows, k, 1));
  constexpr int threads = 128;
  const int words = k / 16;
  const dim3 grid((words + threads - 1) / threads, rows);
  #define EMIT(N) qg128_nvfp4_sfb<N><<<grid, threads, 0, stream>>>( \
      planes, scales, centers, gain, packed, sfb, layout, words, n * words, start_row * words)
  switch (bits) {
    case 2: EMIT(1); break;
    case 4: EMIT(2); break;
    case 6: EMIT(3); break;
    case 8: EMIT(4); break;
    default: return cudaErrorInvalidValue;
  }
  #undef EMIT
  return cudaPeekAtLastError();
}
