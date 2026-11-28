#pragma once

// SM120, BF16 A, one QG128 MoBiQuant bank. Physical plane 0 contains base digits.
// Each consecutive 2-bit plane uses Humming's 16K-by-64N W2 warp permutation.
#include <humming/utils/all.cuh>
#include <humming/utils/ptx/arithmetic.cuh>
#include <humming/utils/ptx/legacy_load.cuh>

template <class Ctx>
CUDA_INLINE void slice_tma_stage(Ctx &ctx, const CUtensorMap *descriptor, int4 *smem,
                                 void *mbar, uint32_t row16, uint32_t col4) {
  using BS = typename Ctx::BlockShape;
  constexpr uint32_t depth = Ctx::ElementQB::kBits / 2;
  constexpr uint32_t vectors_per_plane = BS::N * BS::K / 64;
  static_assert(Ctx::kUseWmma && Ctx::kUseTmaB && Ctx::kMultiCastSizeB == 1);
  if (ctx.load_thread_id() == 0) {
#if defined(HUMMING_MOBIQUANT_BULK) && HUMMING_MOBIQUANT_BULK
    // The descriptor's fourth box dimension equals the active plane count.
    // The bytes and the mbarrier transaction count are identical to the loop.
    tma_load_4d<1, Ctx::kEvictWeightsFirst>(descriptor, smem, mbar, 0, col4 / 4, row16, 0);
#else
    PRAGMA_UNROLL
    for (uint32_t p = 0; p < depth; ++p)
      tma_load_4d<1, Ctx::kEvictWeightsFirst>(descriptor, smem + p * vectors_per_plane,
                                               mbar, 0, col4 / 4, row16, p);
#endif
  }
}

template <class Ctx>
CUDA_INLINE void slice_copy_stage(Ctx &ctx, const int4 *bank, int4 *smem,
                                  uint32_t row16, uint32_t col4) {
  using BS = typename Ctx::BlockShape;
  constexpr uint32_t depth = Ctx::ElementQB::kBits / 2;
  constexpr uint32_t cols = BS::N / 4;
  constexpr uint32_t vectors = BS::K / 16 * cols;
  constexpr uint32_t rows_global = Ctx::kWeightShapeK / 16;
  constexpr uint32_t cols_global = Ctx::kWeightShapeN / 4;
  constexpr uint64_t plane_stride = uint64_t(rows_global) * cols_global;
  constexpr uint32_t threads = Ctx::kNumLoadThreads;
  static_assert(Ctx::kUseWmma && !Ctx::kUseTmaB && !Ctx::kUseRawWeight && !Ctx::kUseFlatWeight);
  static_assert(Ctx::ElementA::kBits == 16 && Ctx::kNumExperts <= 1);
  static_assert(depth >= 1 && depth <= 4 && BS::K % 16 == 0 && BS::N % 4 == 0);
  // All lanes of a load group cooperate on contiguous 16-byte vectors. The stage
  // occupies exactly the original active-bitwidth B allocation. A, BS, producer
  // phase barriers, asynchronous commit/wait and consumer scheduling are upstream.
  PRAGMA_UNROLL
  for (uint32_t it = 0; it < CEIL_DIV(vectors * depth, threads); ++it) {
    uint32_t idx = ctx.load_thread_id() + it * threads;
    uint32_t plane = idx / vectors;
    uint32_t intra = idx % vectors;
    uint32_t row = row16 + intra / cols;
    uint32_t col = col4 + intra % cols;
    bool writes = (vectors * depth % threads == 0) || idx < vectors * depth;
    uint64_t offset = plane * plane_stride + uint64_t(row) * cols_global + col;
    if constexpr (Ctx::kWeightShapeK % BS::K == 0 && Ctx::kWeightShapeN % BS::N == 0) {
      legacy_load_pred<Ctx::kUseCpAsync, int4, 0, Ctx::kEvictWeightsFirst>(bank + offset, smem + idx, writes);
    } else {
      legacy_load_zfill_pred<Ctx::kUseCpAsync>(bank + offset, smem + idx,
                                              row < rows_global && col < cols_global, writes);
    }
  }
}

template <class Ctx>
CUDA_INLINE void slice_load_fragment(Ctx &ctx, const int4 *smem, uint32_t *dst, uint32_t iter) {
  using BS = typename Ctx::BlockShape;
  using WS = typename Ctx::WarpShape;
  constexpr uint32_t depth = Ctx::ElementQB::kBits / 2;
  constexpr uint32_t plane_vectors = BS::N * BS::K / 64;
  constexpr uint32_t row_vectors = BS::N / 4;
  constexpr bool half = WS::N == 32;
  static_assert(WS::N == 32 || WS::N == 64);
  uint32_t nw = ctx.n_warp_id() / (half ? 2 : 1);
  uint32_t idx = nw * 32 + ctx.lane_id();
  if constexpr (Ctx::K_WARPS > 1) {
    idx += Ctx::N_WARPS / (half ? 2 : 1) * 32 * Ctx::kWarpIters * ctx.k_warp_id();
  }
  PRAGMA_UNROLL
  for (uint32_t p = 0; p < depth; ++p) {
    const int4 *base = smem + p * plane_vectors + iter * row_vectors;
    if constexpr (half) {
      dst[p] = reinterpret_cast<const uint32_t *>(base)[idx * 2 + ctx.warp_id() % 2];
    } else {
      reinterpret_cast<uint2 *>(dst)[p] = reinterpret_cast<const uint2 *>(base)[idx];
    }
  }
}

CUDA_INLINE nv_bfloat162 slice_bf16x2(uint32_t bits) {
  return *reinterpret_cast<nv_bfloat162 *>(&bits);
}

// Join eight even or eight odd base-4 digit positions at once. The immediate
// alternating-bit mask lets the compiler form the shift-and-select with LOP3.
CUDA_INLINE uint32_t slice_zip_nibbles(uint32_t upper, uint32_t lower, uint32_t odd) {
  constexpr uint32_t mask = 0xccccccccu;
  if (odd == 0)
    return ((upper << 2) & mask) | (lower & ~mask);
  return (upper & mask) | ((lower >> 2) & ~mask);
}

template <uint32_t Bits, uint32_t Words>
CUDA_INLINE uint32_t slice_zip_code(const uint32_t *planes, uint32_t idx) {
  const uint32_t word = idx / 8;
  const uint32_t pos = idx % 8;
  if constexpr (Bits == 2)
    return (planes[word] >> (2 * pos)) & 0x00030003u;
  const uint32_t hi = slice_zip_nibbles(planes[word], planes[Words + word], pos % 2);
  if constexpr (Bits == 4)
    return (hi >> (4 * (pos / 2))) & 0x000f000fu;
  if constexpr (Bits == 6) {
    const uint32_t nibs = (hi >> (4 * ((pos / 2) % 2))) & 0x0f0f0f0fu;
    const uint32_t lows = (planes[2 * Words + word] >> (2 * (pos % 4))) & 0x03030303u;
    return (((nibs << 2) | lows) >> (8 * (pos / 4))) & 0x003f003fu;
  }
  const uint32_t lo = slice_zip_nibbles(planes[2 * Words + word], planes[3 * Words + word], pos % 2);
  const uint32_t bytes = ((pos / 2) % 2 == 0)
      ? ((hi << 4) & 0xf0f0f0f0u) | (lo & 0x0f0f0f0fu)
      : (hi & 0xf0f0f0f0u) | ((lo >> 4) & 0x0f0f0f0fu);
  return (bytes >> (8 * (pos / 4))) & 0x00ff00ffu;
}

template <class Ctx>
CUDA_INLINE void slice_decode_affine(const uint32_t *planes, uint32_t j, uint32_t *out,
                                     uint32_t scales, uint32_t centers) {
  constexpr uint32_t bits = Ctx::ElementQB::kBits;
  constexpr uint32_t depth = bits / 2;
  constexpr uint32_t words = Ctx::WarpShape::N / 32;
  PRAGMA_UNROLL
  for (uint32_t i = 0; i < 4; ++i) {
    uint32_t idx = 4 * j + i;
#if defined(HUMMING_MOBIQUANT_ZIP) && HUMMING_MOBIQUANT_ZIP
    uint32_t code = slice_zip_code<bits, words>(planes, idx);
#else
    uint32_t shift = 2 * (idx % 8);
    uint32_t code = (planes[idx / 8] >> shift) & 0x00030003u;
    PRAGMA_UNROLL
    for (uint32_t p = 1; p < depth; ++p)
      code = (code << 2) | ((planes[p * words + idx / 8] >> shift) & 0x00030003u);
#endif
    // Represent (q+.5)/4^(depth-1) - 2 exactly in BF16, including W8 endpoints.
    // The centered transform avoids rounding a large floating zero-point before
    // subtracting it. The group's only operands are s0 and (2-z0)*s0.
    nv_bfloat162 normalized;
    if constexpr (bits < 8) {
      constexpr uint32_t base = 0x4281u - (bits-2)*0x80u;
      constexpr uint32_t center = bits == 2 ? 0x4284u : bits == 4 ? 0x4190u : 0x40c0u;
      normalized = sub_f162(slice_bf16x2((code << 1) | (base * 0x10001u)),
                            slice_bf16x2(center * 0x10001u));
    } else {
      uint32_t magnitude = (code & 0x007f007fu) | 0x40004000u;
      uint32_t base = ((~code) & 0x00800080u) | 0x40004000u;
      normalized = add_f162(sub_f162(slice_bf16x2(magnitude), slice_bf16x2(base)),
                            slice_bf16x2(0x3c003c00u));
    }
#if defined(HUMMING_MOBIQUANT_INTRINSIC_BROADCAST) && HUMMING_MOBIQUANT_INTRINSIC_BROADCAST
    const nv_bfloat162 scale_pair = slice_bf16x2(scales);
    const nv_bfloat162 center_pair = slice_bf16x2(centers);
    const auto scale = i < 2 ? __low2bfloat162(scale_pair) : __high2bfloat162(scale_pair);
    const auto center = i < 2 ? __low2bfloat162(center_pair) : __high2bfloat162(center_pair);
    nv_bfloat162 val = fma_f162(normalized, scale, center);
#else
    uint32_t perm = i < 2 ? 0x1010 : 0x3232;
    nv_bfloat162 val = fma_f162(normalized, slice_bf16x2(__byte_perm(scales,scales,perm)),
                               slice_bf16x2(__byte_perm(centers,centers,perm)));
#endif
    out[i] = *reinterpret_cast<uint32_t *>(&val);
  }
}
