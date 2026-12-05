#pragma once
#include <humming/kernel/humming_ws_progressive.cuh>
#include <humming/datatype/quad_prefix.cuh>
namespace humming::progressive {
// Give IMMA sixteen weight rows as operand A and eight token rows as B.
// Five 8-token fragments cover the GR00T action sequence without padding.
CUDA_INLINE void transposed_imma(int (&d)[4], uint4 a, uint32_t lo, uint32_t hi) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(lo), "r"(hi));
}
// Paired output readers advance across N while the accumulator lanes run along
// K's fragment layout. Rotate their component and N-warp bits into the banks
// that are constant for an adjacent pair. Each producing warp still performs
// a permutation of all 32 banks.
template<bool Swizzle>
CUDA_INLINE int partial_lane(int lane, int component, int weight_warp) {
    if constexpr (Swizzle)
        return lane ^ (component << 1) ^ weight_warp;
    return lane;
}
// One warp consumes two eight-channel bank tiles. Keep the next K group's
// packed prefix and affine coefficients live while the current IMMA runs.
template<int P> struct QuadGroup {
    uint32_t words[2][2][P];
    float scale[2], offset[2];
    __device__ __forceinline__ void fetch(const MsGemm &g, int n, int kg, int groups, size_t stride) {
        const int lane = threadIdx.x & 31;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const size_t tile = size_t(n / 8 + r) * groups + kg;
            const auto *src = static_cast<const uint32_t *>(g.planes) + tile * 64 + (lane % 4) * 8 + lane / 4;
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int p = 0; p < P; ++p)
                    words[h][r][p] = src[p * stride + h * 32];
            size_t idx = size_t(n + r * 8 + lane / 4) * groups + kg;
            scale[r] = float(static_cast<const half *>(g.scales)[idx]);
            offset[r] = float(static_cast<const half *>(g.neg_sz)[idx]);
        }
    }
};
template <int P, int MT, int NF, int KW, int KG, int NW, int Tokens, bool ContiguousK, bool PairStore,
          bool Swizzle, bool Plain = false, bool Prefetch = false>
__device__ void transpose_tile(const MsGemm &g, float *partial, int n0, const float *cached_sums = nullptr,
                               uint4 *shared_x = nullptr) {
    constexpr int threads = NW * KW * 32, tile_n = NW * 8 * NF,
                  token_tiles = Tokens == 0 ? MT * 2 : ((Tokens + 7) / 8 < MT * 2 ? (Tokens + 7) / 8 : MT * 2);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, wn = warp % NW, wk = warp / NW;
    // Runtime shapes use one 16-token fragment per y tile. Existing
    // fixed shapes retain their unrolled whole-sequence schedules.
    const int tokens = Tokens ? Tokens : g.m;
    const int groups = KG ? KG : (g.k + 127) / 128;
    const int m0 = Tokens ? blockIdx.x % ((tokens + MT * 16 - 1) / (MT * 16)) * MT * 16 :
                            blockIdx.y * MT * 16;
    const size_t stride = emboquant::plane_stride(emboquant::effective_plane_rows(g.n, g.plane_rows), groups) / 4;
    float acc[NF / 2][token_tiles][4]{};
    const int steps = (groups + KW - 1) / KW;
    QuadGroup<P> next;
    if constexpr (Prefetch) {
        static_assert(NF == 2 && KG % KW == 0 && Tokens > 0);
        next.fetch(g, n0 + wn * 16, ContiguousK ? wk * steps : wk, groups, stride);
    }
    // A runtime loop keeps the large 41-token, 48-group instantiations
    // within the register file. The legacy schedules retain full unrolling.
#pragma unroll (Prefetch || KG == 0 ? 1 : (KG + KW - 1) / KW)
    for (int it = 0; it < steps; ++it) {
        int kg = ContiguousK ? wk * steps + it : it * KW + wk;
        if (kg >= groups)
            break;
        QuadGroup<P> current;
        if constexpr (Prefetch) {
            current = next;
            if (it + 1 < steps)
                next.fetch(g, n0 + wn * 16, kg + (ContiguousK ? 1 : KW), groups, stride);
            if constexpr (NW > 1) {
                if (it) __syncthreads();
                // The N warps jointly read each row fragment once for their K warp.
                for (int i = wn * 32 + lane; i < MT * 4 * 32; i += NW * 32) {
                    const int mt = i / 128, sub = i % 128;
                    shared_x[wk * MT * 128 + i] = static_cast<const uint4 *>(g.fp8)[
                        ((mt * groups + kg) * 128) + sub];
                }
                __syncthreads();
            }
        }
        int dot[NF / 2][token_tiles][4]{};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint2 wt[NF / 2][2][2];
#pragma unroll
            for (int nf = 0; nf < NF / 2; ++nf) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int word = h * 32 + (lane % 4) * 8 + lane / 4;
                    const auto *base = static_cast<const uint32_t *>(g.planes) +
                                       (size_t(n0 / 8 + (nf * NW + wn) * 2 + r) * groups + kg) * 64 + word;
                    if constexpr (Prefetch) quad_prefix_words<P>(current.words[h][r], wt[nf][r]);
                    else quad_prefix<P>(base, stride, wt[nf][r]);
                }
            }
#pragma unroll
            for (int t = 0; t < 2; ++t) {
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if (m0 + mt * 16 >= tokens)
                        continue;
                    uint4 a;
                    if constexpr (Prefetch && NW > 1)
                        a = shared_x[((wk * MT + mt) * 4 + h * 2 + t) * 32 + lane];
                    else a = static_cast<const uint4 *>(
                        g.fp8)[(((m0 / 16 + mt) * groups + kg) * 4 + h * 2 + t) * 32 + lane];
#pragma unroll
                    for (int nf = 0; nf < NF / 2; ++nf) {
                        auto w = make_uint4(wt[nf][0][t].x, wt[nf][1][t].x, wt[nf][0][t].y, wt[nf][1][t].y);
                        transposed_imma(dot[nf][mt * 2], w, a.x, a.z);
                        if (mt * 2 + 1 < token_tiles && m0 + mt * 16 + 8 < tokens)
                            transposed_imma(dot[nf][mt * 2 + 1], w, a.y, a.w);
                    }
                }
            }
        }
#pragma unroll
        for (int nf = 0; nf < NF / 2; ++nf) {
#pragma unroll
            for (int wt = 0; wt < 2; ++wt) {
                int col = n0 + (nf * NW + wn) * 16 + wt * 8 + lane / 4;
                int idx = col * groups + kg;
                float gain = Prefetch ? current.scale[wt] : float(static_cast<const half *>(g.scales)[idx]);
                float offset = Prefetch ? current.offset[wt] : float(static_cast<const half *>(g.neg_sz)[idx]);
                float scale = gain / float(1 << (2 * P - 2));
                float a = fmaf(0.5f, scale, offset);
#pragma unroll
                for (int mt = 0; mt < token_tiles; ++mt) {
                    if (m0 + 8 * mt >= tokens)
                        continue;
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        int row = m0 + mt * 8 + (lane % 4) * 2 + b;
                        // Only an incomplete 8-token fragment needs a protected sum index.
                        int sum_row = tokens % 8 ? min(row, tokens - 1) : row;
                        float sums = (Prefetch ? cached_sums : static_cast<const float *>(g.fp8_group_sums))[sum_row * groups + kg];
                        int i = 2 * wt + b;
                        acc[nf][mt][i] = fmaf(float(dot[nf][mt][i]), scale, fmaf(sums, a, acc[nf][mt][i]));
                    }
                }
            }
        }
    }
#pragma unroll
    for (int nf = 0; nf < NF / 2; ++nf)
#pragma unroll
        for (int mt = 0; mt < token_tiles; ++mt)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if constexpr (KW == 1) {
                    int row = m0 + mt * 8 + (lane % 4) * 2 + i % 2,
                        col = n0 + (nf * NW + wn) * 16 + lane / 4 + (i / 2) * 8;
                    if (row < tokens)
                        epilogue(g, row, col, acc[nf][mt][i]);
                } else {
                    int base = ((nf * token_tiles + mt) * 4 + i) * threads + warp * 32;
                    partial[base + partial_lane<Swizzle>(lane, i, wn)] = acc[nf][mt][i];
                }
            }
    if constexpr (KW > 1) {
        __syncthreads();
        // The aligned identity epilogue reduces adjacent columns in register pairs.
        // Shifted BF16 views and fused epilogues use the scalar store below.
        if constexpr (PairStore) {
            if (Plain || (!g.residual && (reinterpret_cast<uintptr_t>(g.out) & 3) == 0)) {
                for (int pair = threadIdx.x; pair < min(tokens - m0, MT * 16) * tile_n / 2; pair += threads) {
                    int row = pair / (tile_n / 2), c = (pair % (tile_n / 2)) * 2, nf = c / (NW * 16);
                    int i = (c % 16 / 8) * 2 + row % 2;
                    int wn_out = c / 16 % NW;
                    int base = ((nf * token_tiles + row / 8) * 4 + i) * threads + wn_out * 32;
                    int lane0 = partial_lane<Swizzle>((c % 8) * 4 + (row % 8) / 2, i, wn_out);
                    int idx = base + lane0, idx1 = Swizzle ? base + (lane0 ^ 4) : idx + 4;
                    float v0 = partial[idx], v1 = partial[idx1];
#pragma unroll
                    for (int k = 1; k < KW; ++k) {
                        v0 += partial[idx + k * NW * 32];
                        v1 += partial[idx1 + k * NW * 32];
                    }
                    float scale = static_cast<const float *>(g.row_scale)[m0 + row];
                    float y0 = v0 * scale, y1 = v1 * scale;
                    if constexpr (!Plain) {
                        if (g.bias) {
                            const auto *b = static_cast<const __nv_bfloat16 *>(g.bias) + n0 + c;
                            y0 += float(b[0]);
                            y1 += float(b[1]);
                        }
                        if (g.activation) {
                            y0 = emboquant::unary_epilogue::apply(y0, g.activation);
                            y1 = emboquant::unary_epilogue::apply(y1, g.activation);
                        }
                    }
                    auto bf = __floats2bfloat162_rn(y0, y1);
                    *reinterpret_cast<__nv_bfloat162 *>(static_cast<__nv_bfloat16 *>(g.out) +
                                                        size_t(m0 + row) * g.n + n0 + c) = bf;
                }
                return;
            }
        }
        if constexpr (!Plain) {
            for (int j = threadIdx.x; j < min(tokens - m0, MT * 16) * tile_n; j += threads) {
                int row = j / tile_n, c = j % tile_n, nf = c / (NW * 16);
                int i = (c % 16 / 8) * 2 + row % 2;
                int wn_out = c / 16 % NW;
                int idx = ((nf * token_tiles + row / 8) * 4 + i) * threads + wn_out * 32 +
                          partial_lane<Swizzle>((c % 8) * 4 + (row % 8) / 2, i, wn_out);
                float dot = partial[idx];
#pragma unroll
                for (int k = 1; k < KW; ++k)
                    dot += partial[idx + k * NW * 32];
                epilogue(g, m0 + row, n0 + c, dot);
            }
        }
    }
}
template <int MT, int NF, int KW, int KG, int NW, int Tokens, bool ContiguousK, bool PairStore,
          bool Swizzle = false>
__global__ void humming_transposed(const __grid_constant__ MsGemm g) {
    __shared__ float partial[KW == 1 ? 1 : MT * NF * KW * NW * 128];
    int n0 = blockIdx.x * NF * NW * 8;
    if constexpr (Tokens)
        n0 = blockIdx.x / ((Tokens + MT * 16 - 1) / (MT * 16)) * NF * NW * 8;
    switch (*g.route >> 1) {
    case 1:
        return transpose_tile<1, MT, NF, KW, KG, NW, Tokens, ContiguousK, PairStore, Swizzle>(g, partial, n0);
    case 2:
        return transpose_tile<2, MT, NF, KW, KG, NW, Tokens, ContiguousK, PairStore, Swizzle>(g, partial, n0);
    case 3:
        return transpose_tile<3, MT, NF, KW, KG, NW, Tokens, ContiguousK, PairStore, Swizzle>(g, partial, n0);
    default:
        return transpose_tile<4, MT, NF, KW, KG, NW, Tokens, ContiguousK, PairStore, Swizzle>(g, partial, n0);
    }
}
template<int Tokens, int Groups, int KW, int NW>
__global__ void transposed_prefetch(const __grid_constant__ MsGemm g) {
    constexpr int MT = (Tokens + 15) / 16;
    __shared__ float sums[Tokens * Groups];
    __shared__ float partial[KW == 1 ? 1 : MT * 2 * KW * NW * 128];
    extern __shared__ uint4 shared_x[];
    for (int i = threadIdx.x; i < Tokens * Groups; i += blockDim.x)
        sums[i] = static_cast<const float *>(g.fp8_group_sums)[i];
    __syncthreads();
    const int n0 = blockIdx.x * NW * 16;
    switch (*g.route >> 1) {
    case 1: return transpose_tile<1,MT,2,KW,Groups,NW,Tokens,false,true,true,false,true>(g,partial,n0,sums,shared_x);
    case 2: return transpose_tile<2,MT,2,KW,Groups,NW,Tokens,false,true,true,false,true>(g,partial,n0,sums,shared_x);
    case 3: return transpose_tile<3,MT,2,KW,Groups,NW,Tokens,false,true,true,false,true>(g,partial,n0,sums,shared_x);
    default: return transpose_tile<4,MT,2,KW,Groups,NW,Tokens,false,true,true,false,true>(g,partial,n0,sums,shared_x);
    }
}
// The common 40-token identity projection writes BF16 pairs. Specializing
// at launch keeps scalar/fused epilogue registers out of its occupancy budget.
__global__ __launch_bounds__(128, 5) void humming_transposed_action_plain(const __grid_constant__ MsGemm g) {
    __shared__ float partial[5 * 4 * 128];
    const int n0 = blockIdx.x * 16;
    switch (*g.route >> 1) {
    case 1: return transpose_tile<1,3,2,4,12,1,40,false,true,true,true>(g, partial, n0);
    case 2: return transpose_tile<2,3,2,4,12,1,40,false,true,true,true>(g, partial, n0);
    case 3: return transpose_tile<3,3,2,4,12,1,40,false,true,true,true>(g, partial, n0);
    default: return transpose_tile<4,3,2,4,12,1,40,false,true,true,true>(g, partial, n0);
    }
}
} // namespace humming::progressive
