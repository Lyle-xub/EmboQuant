// Adapted from Humming's persistent producer/issuer/epilogue scheduling.
// The input ring and TMEM allocation outlive each output tile.
#pragma once
#include "emboquant/api.h"
#include "emboquant/nvfp4_decode.cuh"
#include "emboquant/register_planes.cuh"
#include "emboquant/int8_progressive.cuh"
#include "emboquant/ptx_sm110a.cuh"
#include <humming/utils/ptx/tma.cuh>
#include <humming/utils/ptx/tcgen05.cuh>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cutlass/arch/barrier.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <algorithm>

namespace emboquant::persistent {
using Bar = cutlass::arch::ClusterBarrier;
using Tx = cutlass::arch::ClusterTransactionBarrier;
using namespace emboquant::umma;

struct Maps {
    CUtensorMap x, sf, out, out_tail;
    bool store_tma;
};
// These projections have at most 32 QG128 groups. One warp
// can reduce a complete output channel without scratch in global memory.
constexpr int MaxGroups = 32;

template <int Group, int T, int Panels, int Q, bool MC, bool Int8> struct Stage {
    static constexpr int Parts = (T + 127) / 128;
    static constexpr int SFBlocks = (T * Panels + ((128 % T == 0 || T % 128 == 0) ? 0 : 120) + 127) / 128;
    alignas(1024) uint8_t x[Panels][Int8 ? Q : 1][MC ? T : T / Group][Int8 ? 128 : 64 * Q];
    alignas(1024) uint8_t w[Int8 ? Q : 1][128][Int8 ? 128 : 64 * Q];
    alignas(16) uint32_t raw_sf[Int8 ? 1 : Q][Int8 ? 1 : SFBlocks][Int8 ? 1 : 2][Int8 ? 1 : 128];
    alignas(
        16) uint32_t x_sf[Int8 ? 1 : Panels][Int8 ? 1 : Q][Int8 ? 1 : 2][Int8 ? 1 : Parts][Int8 ? 1 : 128],
        w_sf[Int8 ? 1 : Q][Int8 ? 1 : 128];
    union {
        uint4 lut[Q][128];
        float2 affine[Q][128];
    };
};

template <int Group, int T, int Panels, int Q, int S, bool MC, bool Int8> struct Shared {
    using St = Stage<Group, T, Panels, Q, MC, Int8>;
    // PTX ISA tcgen05.mma matrix-shape table: the integer instruction
    // has a different N granularity from block-scaled NVFP4.
    static_assert(!Int8 || (Group == 1 ? T % (T <= 32 ? 8 : 16) == 0 : T % 32 == 0),
                  "unsupported tcgen05.kind::i8 N dimension");
    static constexpr int OC = T * Panels;
    static constexpr int OB = (OC * 2 + (Int8 ? 0 : 4 * (1 + St::Parts)) <= 512) ? 2 : 1;
    // Scale copies and all dependent MMAs are issued by a single thread, in
    // order on the tensor core queue. One scale bundle is reused each K64.
    static constexpr int sfbase = OC * OB;
    static constexpr int need = sfbase + (Int8 ? 0 : 4 * (1 + St::Parts));
    static_assert(need <= 512);
    static constexpr int columns = need <= 64 ? 64 : need <= 128 ? 128 : need <= 256 ? 256 : 512;
    St ring[S];
    struct alignas(128) Metadata {
        union {
            struct {
                uint16_t scale[128 * MaxGroups], neg[128 * MaxGroups];
            };
            uint8_t palette[128 * MaxGroups * 3];
        };
    } metadata[2];
    float row_dequant[2][128];
    alignas(128) __nv_bfloat16 out[2][32][128];
    uint64_t full[S], ready[S], retired[S], meta[2], meta_free[2], header[S], acc_ready[OB], acc_free[OB];
    uint32_t tmem;
};

#if !defined(__CUDA_ARCH__) || defined(__CUDA_ARCH_FEAT_SM110_ALL)
// TMEM supplies eight tokens for one weight channel per lane. Exchange the
// three low token/channel bits in an eight-lane butterfly before STS.128.
__device__ __forceinline__ uint4 transpose_bf16(const uint32_t *v, int lane) {
    uint32_t pair[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        auto bf = __floats2bfloat162_rn(__uint_as_float(v[2 * i]), __uint_as_float(v[2 * i + 1]));
        uint32_t a = *reinterpret_cast<const uint32_t *>(&bf);
        uint32_t b = __shfl_xor_sync(0xffffffffu, a, 1);
        pair[i] = __byte_perm(a, b, (lane & 1) ? 0x3276 : 0x5410);
    }
#pragma unroll
    for (int bit = 1; bit <= 2; bit *= 2) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i & bit)
                continue;
            bool upper = lane & (2 * bit);
            uint32_t v = __shfl_xor_sync(0xffffffffu, upper ? pair[i] : pair[i + bit], 2 * bit);
            if (upper)
                pair[i] = v;
            else
                pair[i + bit] = v;
        }
    }
    return make_uint4(pair[0], pair[1], pair[2], pair[3]);
}

__device__ __forceinline__ void bulk(const void *src, void *dst, int bytes, uint64_t *bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];" ::"r"(
                     smem(dst)),
                 "l"(src), "r"(bytes), "r"(smem(bar))
                 : "memory");
}
template <int G> __device__ __forceinline__ void cluster_arrive(uint64_t *p) {
    if constexpr (G == 1)
        Bar::arrive(p);
    else
        Bar::arrive(p, 0u, 1u);
}
template <int G, int T, int Panels> struct Tiles {
    int id, rank, nc, mc;
    __device__ Tiles(MsGemm const &args)
        : id(blockIdx.x / G), rank(blockIdx.x % G), nc((args.n + G * 128 - 1) / (G * 128)),
          mc((args.m + T * Panels - 1) / (T * Panels)) {}
    __device__ int count() const { return id >= nc * mc ? 0 : (nc * mc - 1 - id) / (gridDim.x / G) + 1; }
    __device__ void get(int seq, int &n, int &m) const {
        int index = id + seq * (gridDim.x / G);
        n = (index / mc * G + rank) * 128;
        m = index % mc * (T * Panels);
    }
};

__device__ __forceinline__ uint32_t permute(uint4 table, uint32_t q) {
    uint32_t a, b;
    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(a) : "r"(table.x), "r"(table.y), "r"(q));
    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(b) : "r"(table.z), "r"(table.w), "r"(q ^ 0x8888));
    return a | b;
}
__device__ __forceinline__ uint2 convert_w4(const uint32_t *p, int stride, uint4 table) {
    uint32_t hi = p[0], lo = p[stride];
    uint32_t ev = ((hi << 2) & 0xcccccccc) | (lo & 0x33333333);
    uint32_t od = (hi & 0xcccccccc) | ((lo >> 2) & 0x33333333);
    return make_uint2(permute(table, ev) | (permute(table, od) << 4),
                      permute(table, ev >> 16) | (permute(table, od >> 16) << 4));
}
// A decode warp owns eight output channels. Its 32 lanes reduce the affine
// ranges across K/128 and transpose each group's fixed-point coefficients
// locally, requiring no block-wide synchronization or auxiliary weight array.
template <int P, int W, class SM>
__device__ __forceinline__ void normalize_rows(const MsGemm &g, SM &sh, int mb, int n0, int groups, int w) {
    const int lane = w & 31;
    for (int tile = w / 32; tile < 16; tile += W / 32) {
        uint32_t header[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int r = tile * 8 + j, idx = r * groups + lane;
            float scale = 0.f, neg = 0.f;
            if (n0 + r < g.n && lane < groups) {
                scale = float(reinterpret_cast<half *>(sh.metadata[mb].scale)[idx]);
                neg = float(reinterpret_cast<half *>(sh.metadata[mb].neg)[idx]);
            }
            float peak = fmaxf(fabsf(neg), fabsf(4.f * scale + neg));
#pragma unroll
            for (int d = 16; d; d >>= 1)
                peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
            float inv;
            asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(inv) : "f"(peak));
            inv = peak > 0.f ? 124.f * inv : 1.f;
            if (lane == 0)
                sh.row_dequant[mb][r] = peak > 0.f ? peak * (1.f / 124.f) : 1.f;
            auto c = (g.fp8_layout == 5) ? i8::group_coefficients<P, true>(scale, neg, inv)
                                         : i8::group_coefficients<P, false>(scale, neg, inv);
            header[j] = ((c.y & 65535u) << 16) | c.x;
        }
        __syncwarp();
        if (lane < groups) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                // Match the eight contiguous output rows handled by a decode warp.
                int idx = (tile * groups + lane) * 8 + j;
                sh.metadata[mb].scale[idx] = uint16_t(header[j]);
                sh.metadata[mb].neg[idx] = uint16_t(header[j] >> 16);
            }
        }
    }
    __syncwarp();
}

template <int G, int T, int Panels, bool Int8, class SM>
__device__ __forceinline__ void store_tile(const MsGemm &g, const Maps &maps, SM &sh, int seq, int mb, int ab,
                                           int n0, int m0, int ep, int &epi_iter) {
    constexpr int OB = SM::OB;
    // Dedicated output warpgroup reads TMEM while other roles prepare
    // the next output tile; each warp writes 32 adjacent columns.

    Bar::wait(&sh.acc_ready[ab], (seq / OB) & 1);
    tcgen05_fence_after_thread_sync();
#pragma unroll
    for (int panel = 0; panel < Panels; ++panel) {
        for (int j = 0; j < T; j += 32, ++epi_iter) {
            int page = epi_iter & 1, len = min(32, T - j);
            if (ep == 0 && maps.store_tma && epi_iter >= 2)
                tma_wait_store_group<1, true>();
            asm volatile("bar.sync 1,128;" ::: "memory");
            for (int h = 0; h < len; h += 8) {
                uint32_t vals[8];
                tcgen05_ld_32x32b_x8(sh.tmem + ab * SM::OC + panel * T + j + h + ((ep & 96) << 16), vals);
                tcgen05_wait_ld();
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    int row = m0 + panel * T + j + h + b, col = n0 + ep;
                    float v = __uint_as_float(vals[b]);
                    if (row < g.m && col < g.n) {
                        if constexpr (Int8) {
                            const float rs = static_cast<const float *>(g.row_scale)[row];
                            v = __int2float_rn(static_cast<int>(vals[b])) * sh.row_dequant[mb][ep] * rs;
                        }
                        size_t id = size_t(row) * g.n + col;
                        if (g.bias)
                            v += float(static_cast<const __nv_bfloat16 *>(g.bias)[col]);
                        if (g.residual)
                            v += float(static_cast<const __nv_bfloat16 *>(g.residual)[id]);
                        if (!maps.store_tma)
                            static_cast<__nv_bfloat16 *>(g.out)[id] = __float2bfloat16_rn(v);
                    }
                    if (maps.store_tma)
                        sh.out[page][h + b][ep] = __float2bfloat16_rn(v);
                }
            }
            tma_fence_async_shared();
            asm volatile("bar.sync 1,128;" ::: "memory");
            if (ep == 0 && maps.store_tma) {
                tma_store_2d(sh.out[page], len == 32 ? &maps.out : &maps.out_tail, n0, m0 + panel * T + j);
                tma_commit_store_group();
            }
        }
    }
    tcgen05_fence_before_thread_sync();
    asm volatile("bar.sync 1,128;" ::: "memory");
    if (ep == 0) {
        cluster_arrive<G>(&sh.acc_free[ab]);
        if constexpr (Int8)
            Bar::arrive(&sh.meta_free[mb]);
    }
}

template <int P, int G, int T, int Panels, int Q, int S, int W, bool MC = true, bool Int8 = false>
__device__ void role_loop(const MsGemm &g, const Maps &maps, Shared<G, T, Panels, Q, S, MC, Int8> &sh) {
    // Warp 0 owns the TMA input stream. Warp 1 issues tcgen05 operations
    // from cluster rank 0. Warps 2/3 prepare FP4 headers. Warps 4..7 drain
    // TMEM, and all later warps unpack the active planes into the SMEM ring.
    using SM = Shared<G, T, Panels, Q, S, MC, Int8>;
    using St = typename SM::St;
    constexpr int OB = SM::OB;
    const int groups = (g.k + 127) / 128, ktiles = (groups + Q - 1) / Q;
    Tiles<G, T, Panels> tiles(g);
    const int rank = tiles.rank, tid = threadIdx.x;
    const int role = tid / 32;
    int iter = 0, epi_iter = 0;
    for (int seq = 0; seq < tiles.count(); ++seq) {
        int n0, m0;
        tiles.get(seq, n0, m0);
        const int mb = seq & 1, ab = seq % OB;
        const int valid8 = max(0, min(16, (g.n + 7) / 8 - n0 / 8));
        if (tid == 0) {
            if (seq >= 2)
                Bar::wait(&sh.meta_free[mb], (seq / 2 - 1) & 1);
            const int groups_here = valid8 * 8 * groups;
            if constexpr (P == 1 && !Int8) {
                const int bytes = groups_here * 3, bulk_bytes = bytes / 16 * 16;
                auto src = static_cast<const uint8_t *>(g.palette) + size_t(n0) * groups * 3;
                for (int i = bulk_bytes; i < bytes; ++i)
                    sh.metadata[mb].palette[i] = src[i];
                Tx::arrive_and_expect_tx(&sh.meta[mb], bulk_bytes);
                if (bulk_bytes)
                    bulk(src, sh.metadata[mb].palette, bulk_bytes, &sh.meta[mb]);
            } else {
                const int bytes = groups_here * 2;
                Tx::arrive_and_expect_tx(&sh.meta[mb], bytes * 2);
                if (bytes) {
                    bulk(static_cast<const uint16_t *>(g.scales) + size_t(n0) * groups, sh.metadata[mb].scale,
                         bytes, &sh.meta[mb]);
                    bulk(static_cast<const uint16_t *>(g.neg_sz) + size_t(n0) * groups, sh.metadata[mb].neg,
                         bytes, &sh.meta[mb]);
                }
            }
        }
        if (role < 4 || tid >= 256) {
            static_assert(W == 256 || W == 512);
            constexpr int packets = 512 / W;
            PlanePair<P> pending[Q][packets];
            const int work = tid - 256;
            if (work >= 0) {
#pragma unroll
                for (int q = 0; q < Q; ++q)
#pragma unroll
                    for (int j = 0; j < packets; ++j)
                        pending[q][j].load(g, n0, work + j * W, q, groups);
            }
            for (int z = 0; z < ktiles; ++z, ++iter) {
                const int kg = z * Q, slot = iter % S, phase = (iter / S) & 1;
                St &st = sh.ring[slot];
                if (tid == 0) {
                    if (iter >= S)
                        Bar::wait(&sh.retired[slot], phase ^ 1);
                    constexpr int xbytes = sizeof(st.x);
                    constexpr int atom = Int8 ? 128 : 64;
                    // Both cluster ranks expect the same multicast bytes.
                    Tx::arrive_and_expect_tx(&sh.full[slot], xbytes + (Int8 ? 0 : sizeof(st.raw_sf)));
                    if (!MC || rank == 0) {
#pragma unroll
                        for (int panel = 0; panel < Panels; ++panel) {
#pragma unroll
                            for (int q = 0; q < (Int8 ? Q : 1); ++q)
                                tma_load_2d<MC ? G : 1>(&maps.x, st.x[panel][q], &sh.full[slot],
                                                        (kg + q) * atom,
                                                        m0 + panel * T + (MC ? 0 : rank * (T / G)));
                        }
                    }
                    if (!Int8 && rank == 0) {
#pragma unroll
                        for (int q = 0; q < Q; ++q)
                            tma_load_2d<G>(&maps.sf, st.raw_sf[q], &sh.full[slot], (kg + q) * 256, m0 / 128);
                    }
                } else if (tid == 32 && rank == 0) {
                    if (z == 0 && seq >= OB)
                        Bar::wait(&sh.acc_free[ab], (seq / OB - 1) & 1);
                    Bar::wait(&sh.ready[slot], phase);
                    tcgen05_fence_after_thread_sync();
                    if constexpr (Int8) {
#pragma unroll
                        for (int q = 0; q < Q; ++q) {
#pragma unroll
                            for (int panel = 0; panel < Panels; ++panel) {
#pragma unroll
                                for (int k = 0; k < 128; k += 32)
                                    tcgen05_mma_i8<T, G>(sh.tmem + ab * SM::OC + panel * T,
                                                         tcgen05_smem_desc<128>(&st.w[q][0][k]),
                                                         tcgen05_smem_desc<128>(&st.x[panel][q][0][k]),
                                                         z || q || k);
                            }
                        }
                    } else
#pragma unroll
                        for (int q = 0; q < Q; ++q) {
                            if (kg + q >= groups)
                                break;
                            tcgen05_cp_scale<G>(sh.tmem + SM::sfbase, st.w_sf[q]);
#pragma unroll
                            for (int panel = 0; panel < Panels; ++panel) {
#pragma unroll
                                for (int h = 0; h < 2; ++h) {
#pragma unroll
                                    for (int sp = 0; sp < St::Parts; ++sp)
                                        tcgen05_cp_scale<G>(
                                            sh.tmem + SM::sfbase + 4 + 4 * sp,
                                            ((m0 + panel * T) % 128) == 0
                                                ? st.raw_sf[q][(m0 + panel * T) / 128 - m0 / 128 + sp][h]
                                                : st.x_sf[panel][q][h][sp]);
                                    tcgen05_mma_mxf4nvf4<T, 16, true, G>(
                                        sh.tmem + ab * SM::OC + panel * T,
                                        tcgen05_smem_desc<64 * Q>(st.w[0][0] + q * 64 + h * 32),
                                        tcgen05_smem_desc<64 * Q>(st.x[panel][0][0] + q * 64 + h * 32),
                                        sh.tmem + SM::sfbase, sh.tmem + SM::sfbase + 4, 0, kg || q || h);
                                }
                            }
                        }
                    commit<G>(&sh.retired[slot]);
                    if (z + 1 == ktiles)
                        commit<G>(&sh.acc_ready[ab]);
                } else if (!Int8 && (role == 2 || role == 3)) {
                    if (iter >= S)
                        Bar::wait(&sh.retired[slot], phase ^ 1);
                    if (z == 0)
                        Bar::wait(&sh.meta[mb], (seq / 2) & 1);
#pragma unroll
                    for (int i = tid - 64; i < 128 * Q; i += 64) {
                        int r = i % 128, q = i / 128;
                        size_t off = size_t(r) * groups + min(kg + q, groups - 1);
                        uint8_t sf = 0;
                        if constexpr (P == 1) {
                            uint32_t a = 0, b = 0;
                            if (n0 + r < g.n) {
                                const auto *pal = sh.metadata[mb].palette + off * 3;
                                a = pal[0];
                                b = pal[1];
                                sf = pal[2];
                            }
                            st.lut[q][r].x =
                                (a & 15) | ((a & 240) << 4) | ((b & 15) << 16) | ((b & 240) << 20);
                        } else {
                            float s = r + n0 < g.n
                                          ? float(reinterpret_cast<half *>(sh.metadata[mb].scale)[off])
                                          : 0;
                            float neg =
                                r + n0 < g.n ? float(reinterpret_cast<half *>(sh.metadata[mb].neg)[off]) : 0;
                            float step = s / float(1 << (2 * P - 2));
                            float a = fmaf(.5f, step, neg), b = fmaf(float((1 << (2 * P)) - 1), step, a);
                            __nv_fp8_e4m3 bs(fmaxf(fmaxf(fabsf(a), fabsf(b)) * (1.f / 6.f), 0x1p-9f));
                            sf = bs.__x;
                            float inv;
                            asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(inv) : "f"(float(bs)));
                            float slope = step * inv, offset = a * inv;
                            if constexpr (P == 2) {
                                uint2 lut{};
#pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    uint32_t v = quantize_pair(fmaf(slope, float(j), offset),
                                                               fmaf(slope, float(j + 8), offset));
                                    if (j < 4)
                                        lut.x |= v << (8 * j);
                                    else
                                        lut.y |= v << (8 * (j - 4));
                                }
                                st.lut[q][r] =
                                    make_uint4(lut.x & 0x0f0f0f0f, lut.y & 0x0f0f0f0f,
                                               (lut.x >> 4) & 0x0f0f0f0f, (lut.y >> 4) & 0x0f0f0f0f);
                            } else
                                st.affine[q][r] = make_float2(slope, offset);
                        }
                        st.w_sf[q][(r % 32) * 4 + r / 32] = uint32_t(sf) * 0x01010101u;
                    }
                    __syncwarp();
                    if ((tid & 31) == 0) {
                        Bar::arrive(&sh.header[slot]);
                        if (z + 1 == ktiles)
                            Bar::arrive(&sh.meta_free[mb]);
                    }
                } else if (tid >= 256) {
                    const int w = tid - 256;
                    PlanePair<P> current[Q][packets];
#pragma unroll
                    for (int q = 0; q < Q; ++q)
#pragma unroll
                        for (int j = 0; j < packets; ++j) {
                            current[q][j] = pending[q][j];
                            if (z + 1 < ktiles)
                                pending[q][j].load(g, n0, w + j * W, kg + Q + q, groups);
                        }
                    if constexpr (Int8) {
                        if (z == 0) {
                            Bar::wait(&sh.meta[mb], (seq / 2) & 1);
                            normalize_rows<P, W>(g, sh, mb, n0, groups, w);
                        }
                    }
                    Bar::wait(&sh.full[slot], phase);
                    if constexpr (!Int8)
                        Bar::wait(&sh.header[slot], phase);
#pragma unroll
                    for (int group = 0; group < Q; ++group) {
#pragma unroll
                        for (int j = 0; j < packets; ++j) {
                            const int pair = w + j * W;
                            int tile = pair / 32, k16 = (pair % 32) / 4;
#pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                int r = tile * 8 + (pair % 4) * 2 + h;
                                uint32_t digits[P];
#pragma unroll
                                for (int p = 0; p < P; ++p)
                                    digits[p] = h ? current[group][j].words[p].y : current[group][j].words[p].x;
                                if constexpr (Int8) {
                                    int idx = (tile * groups + kg + group) * 8 + r % 8;
                                    unsigned b = sh.metadata[mb].neg[idx];
                                    uint2 coeff = make_uint2(sh.metadata[mb].scale[idx],
                                        (g.fp8_layout == 5 && P <= 2) ? (b & 255u) * 0x01010101u : b * 0x10001u);
                                    uint4 payload = g.fp8_layout == 5
                                        ? i8::decode_int8<P, true>(digits, coeff)
                                        : i8::transpose_bytes(i8::decode_int8<P, false>(digits, coeff));
                                    int pos = (k16 ^ (r & 7)) * 16;
                                    *reinterpret_cast<uint4 *>(&st.w[group][r][pos]) = payload;
                                } else {
                                    uint2 val;
                                    if constexpr (P == 1) {
                                        val = decode16<1>(digits, 1, 0, 0, make_uint2(st.lut[group][r].x, 0));
                                    } else if constexpr (P == 2) {
                                        val = convert_w4(digits, 1, st.lut[group][r]);
                                    } else {
                                        float2 a = st.affine[group][r];
                                        val = decode16<P>(digits, 1, a.x, a.y, make_uint2(0, 0));
                                    }
                                    int pos = (group * 64 + k16 * 8) ^ (Q == 1 ? (r & 6) * 8 : (r & 7) * 16);
                                    *reinterpret_cast<uint2 *>(&st.w[0][r][pos]) = val;
                                }
                            }
                        }
                    }
                    if constexpr (G == 2 && MC) {
                        if (rank == 1) {
#pragma unroll
                            for (int i = w; i < Panels * (T / 2) * (Int8 ? 8 : 4) * Q; i += W) {
                                constexpr int half = (T / 2) * (Int8 ? 8 : 4 * Q);
                                int bundle = i / half, p = i % half;
                                auto *words = reinterpret_cast<uint4 *>(
                                    st.x[bundle / (Int8 ? Q : 1)][bundle % (Int8 ? Q : 1)]);
                                words[p] = words[p + half];
                            }
                        }
                    }
                    if constexpr (!Int8)
#pragma unroll
                        for (int i = w; i < Panels * Q * 2 * St::Parts * 128; i += W) {
                            int token = (i % 128) / 4 + (i % 4) * 32 + ((i / 128) % St::Parts) * 128;
                            int h = (i / (St::Parts * 128)) % 2, q = (i / (2 * St::Parts * 128)) % Q,
                                panel = i / (Q * 2 * St::Parts * 128);
                            if (((m0 + panel * T) % 128) == 0)
                                continue;
                            int abs = m0 + panel * T + token;
                            int atom = abs / 128 - m0 / 128;
                            st.x_sf[panel][q][h][i % (St::Parts * 128) / 128][i % 128] =
                                token < T && abs < g.m
                                    ? st.raw_sf[q][atom][h][(abs % 32) * 4 + (abs % 128) / 32]
                                    : 0;
                        }
                    tma_fence_async_shared();
                    __syncwarp();
                    if ((w & 31) == 0)
                        cluster_arrive<G>(&sh.ready[slot]);
                }
            }
        } else {
            store_tile<G, T, Panels, Int8>(g, maps, sh, seq, mb, ab, n0, m0, tid - 128, epi_iter);
        }
    }
    if (tid == 128 && maps.store_tma)
        tma_wait_store_group<0>();
}

#endif

template <int G, int T, int M, int Q, int S, int W, bool MC = true, bool Int8 = false>
__global__ __launch_bounds__(256 + W, 1) void kernel(const __grid_constant__ Maps maps, MsGemm g) {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM110_ALL)
    __trap();
#else
    extern __shared__ __align__(1024) unsigned char storage[];
    using SM = Shared<G, T, M, Q, S, MC, Int8>;
    auto &sh = *reinterpret_cast<SM *>(storage);
    const int tid = threadIdx.x;
    if (tid < S) {
        Bar::init(&sh.full[tid], 1);
        Bar::init(&sh.ready[tid], W / 32 * G);
        Bar::init(&sh.retired[tid], 1);
        Bar::init(&sh.header[tid], 2);
    }
    if (tid < 2) {
        Bar::init(&sh.meta[tid], 1);
        Bar::init(&sh.meta_free[tid], Int8 ? 1 : 2);
    }
    if (tid < SM::OB) {
        Bar::init(&sh.acc_ready[tid], 1);
        Bar::init(&sh.acc_free[tid], G);
    }
    using Alloc = std::conditional_t<G == 1, cute::TMEM::Allocator1Sm, cute::TMEM::Allocator2Sm>;
    Alloc alloc;
    if (tid < 32) {
        alloc.allocate(SM::columns, &sh.tmem);
        alloc.release_allocation_lock();
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    synchronize<G>();
    switch (*g.route >> 1) {
    case 1:
        role_loop<1, G, T, M, Q, S, W, MC, Int8>(g, maps, sh);
        break;
    case 2:
        role_loop<2, G, T, M, Q, S, W, MC, Int8>(g, maps, sh);
        break;
    case 3:
        role_loop<3, G, T, M, Q, S, W, MC, Int8>(g, maps, sh);
        break;
    default:
        role_loop<4, G, T, M, Q, S, W, MC, Int8>(g, maps, sh);
    }
    tcgen05_fence_before_thread_sync();
    synchronize<G>();
    if (tid < 32)
        alloc.free(sh.tmem, SM::columns);
#endif
}

inline CUresult encode(CUtensorMap &map, const void *ptr, CUtensorMapDataType type, uint64_t x, uint64_t y,
                       uint64_t pitch, uint32_t bx, uint32_t by,
                       CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_NONE,
                       CUtensorMapL2promotion promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
    cuuint64_t dimensions[]{x, y}, stride[]{pitch};
    cuuint32_t box[]{bx, by}, steps[]{1, 1};
    return cuTensorMapEncodeTiled(&map, type, 2, const_cast<void *>(ptr), dimensions, stride, box, steps,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, promotion,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

template <int G, int T, int M, int Q, int S, int W, bool MC = true, bool Int8 = false>
int launch(const MsGemm &g, cudaStream_t stream) {
    if ((Int8 ? (!g.fp8 || !g.row_scale || (g.fp8_layout != 3 && g.fp8_layout != 5))
              : (!g.fp4 || !g.sfa || !g.palette)) ||
        !g.planes || !g.scales || !g.neg_sz || !g.route || !g.out || g.k <= 0 || g.m <= 0 || g.n <= 0 ||
        g.activation)
        return cudaErrorInvalidValue;
    int groups = (g.k + 127) / 128;
    if (groups > MaxGroups || (Q > 1 && groups % Q))
        return cudaErrorNotSupported;
    Maps maps{};
    auto swizzle = Q == 1 && !Int8 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
    constexpr int atom = Int8 ? 128 : 64;
    if (encode(maps.x, Int8 ? g.fp8 : g.fp4, CU_TENSOR_MAP_DATA_TYPE_UINT8, groups * atom, g.m, groups * atom,
               (Int8 ? atom : atom * Q), MC ? T : T / G, swizzle) != CUDA_SUCCESS ||
        (!Int8 && encode(maps.sf, g.sfa, CU_TENSOR_MAP_DATA_TYPE_UINT32, groups * 256, (g.m + 127) / 128,
                         groups * 1024, 256, Stage<G, T, M, Q, MC, Int8>::SFBlocks) != CUDA_SUCCESS))
        return cudaErrorInvalidValue;
    maps.store_tma = (g.n % 8 == 0 && reinterpret_cast<uintptr_t>(g.out) % 16 == 0);
    if (maps.store_tma && (encode(maps.out, g.out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, g.n, g.m,
                                  uint64_t(g.n) * 2, 128, 32) != CUDA_SUCCESS ||
                           encode(maps.out_tail, g.out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, g.n, g.m,
                                  uint64_t(g.n) * 2, 128, T % 32 ? T % 32 : 32) != CUDA_SUCCESS))
        return cudaErrorInvalidValue;
    // A cooperative cluster persists across its complete output tile sequence.
    int jobs = (g.n + G * 128 - 1) / (G * 128) * ((g.m + T * M - 1) / (T * M));
    constexpr int bytes = sizeof(Shared<G, T, M, Q, S, MC, Int8>);
    auto fn = kernel<G, T, M, Q, S, W, MC, Int8>;
    auto rc = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (rc != cudaSuccess)
        return rc;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {G, 1, 1};
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(G * std::min(jobs, 20 / G));
    cfg.blockDim = 256 + W;
    cfg.dynamicSmemBytes = bytes;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    cfg.stream = stream;
    return cudaLaunchKernelEx(&cfg, fn, maps, g);
}
} // namespace emboquant::persistent
