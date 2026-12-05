// Direct register transcode into Humming's K-major block-scaled TCGen05
// operands. A second E2M1 term preserves the higher prefix digits.
#include "emboquant/api.h"
#include "emboquant/gate_up_epilogue.cuh"
#include "emboquant/common.cuh"
#include "emboquant/register_fp4.cuh"
#include "emboquant/register_planes.cuh"
#include "emboquant/ptx_sm110a.cuh"
#include "emboquant/unary_epilogue.cuh"
#include <humming/utils/ptx/tcgen05.cuh>
#include <humming/utils/ptx/tma.cuh>
#include <humming/utils/ptx/shared.cuh>
#include <humming/utils/ptx/warp.cuh>
#include <cutlass/arch/barrier.h>
#include <cute/arch/copy_sm100.hpp>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <type_traits>

namespace {
namespace pack = emboquant::register_fp4;
using namespace emboquant::umma;
using Bar = cutlass::arch::ClusterBarrier;
using Tx = cutlass::arch::ClusterTransactionBarrier;
constexpr int siglip_groups = 9, siglip_batch = 3, siglip_threads = 384;
constexpr int correction_threads = 128;
struct Maps {
    CUtensorMap x, sf, y;
};

struct PlaneMaps : Maps {
    CUtensorMap plane[4];
};
template <int Q> using KernelMaps = std::conditional_t<Q == 0, Maps, PlaneMaps>;
template <int Q> struct GateMaps : KernelMaps<Q> { emboquant::gate_up::Output output; };
template <int Q, bool Gate> using LaunchMaps = std::conditional_t<Gate, GateMaps<Q>, KernelMaps<Q>>;


// Each TMA box fetches Q contiguous K128 groups for a stripe of eight weight
// rows. Separate per-plane maps preserve the N-tail bounds of each allocation.
template <int Rows, int Q, int Slots, bool KeepWeights = false> struct PlaneRing {
    static constexpr int slots = Slots;
    alignas(128) uint32_t words[slots][4][Rows / 8][Q][64];
    uint64_t full[slots], free[slots];
};

// M256 keeps K0..3 weights in the four operand stages and K4..8 here.
// The raw area serves either a five-page W2 prefix or a rolling wider
// prefix. Both are dead before the two output panels reuse the same bytes.
template <int Rows, int Q, int Slots> struct PlaneRing<Rows, Q, Slots, true> {
    static_assert(Rows == 64 && Q == 2 && Slots == 2);
    static constexpr int slots = Slots, w2_pages = (siglip_groups + Q - 1) / Q;
    using Weight = uint8_t[2][Rows][64];
    struct WeightView { Weight &w; };
    Weight extra_weights[siglip_groups - 4];
    union alignas(128) {
        uint32_t words[slots][4][Rows / 8][Q][64];
        uint32_t w2_words[w2_pages][Rows / 8][Q][64];
    };
    uint64_t full[w2_pages], free[slots];
};

// Each CTA stages its own token panels immediately after the raw plane ring.
template <int Panels, int Tokens> struct alignas(128) SiglipInputSums {
    static constexpr int panel_values = Tokens * siglip_groups;
    float values[Panels * panel_values];
    uint64_t full;
};

template <int G, int T, int Panels, bool Flip> struct Stage {
    // Flip puts tokens on the instruction M axis: a 2-SM cluster then
    // covers all 512 tokens with two accumulators of only 128 columns each.
    static constexpr int meta_rows = Flip ? T : 128;
    static constexpr int weight_parts = (meta_rows + 127) / 128;
    static constexpr int weights = Flip ? T / G : 128;
    static constexpr int workers = 128 * (weights / 64);
    static constexpr int tokens = Flip ? 128 : T / G;
    static constexpr int parts = Flip ? 1 : (T + 127) / 128;
    static constexpr int scale_cols = 8 * weight_parts + Panels * 8 * parts;
    static constexpr bool remap = !Flip && T % 128 != 0;
    static constexpr int atoms = Flip ? 1 : (T + (remap ? 120 : 0) + 127) / 128;
    alignas(512) uint8_t x[Panels][tokens][64], w[2][weights][64];
    alignas(128) uint32_t sf_in[Panels][atoms][2][128];
    alignas(16) uint32_t sf[2 * weight_parts + (remap ? Panels * parts * 2 : 0)][128];

    __device__ __forceinline__ uint32_t *weight_scale(int term, int part) {
        return sf[term * weight_parts + part];
    }
    __device__ __forceinline__ uint32_t *remapped_scale(int panel, int part, int h) {
        return sf[2 * weight_parts + (panel * parts + part) * 2 + h];
    }
};
enum { siglip_decoder_warps = 8 };

template <int G, int T, int Panels, int S, bool Flip, int MetaGroups, bool Early, bool PackedSums = false> struct Shared {
    using St = Stage<G, T, Panels, Flip>;
    // Packed SigLIP launches require N divisible by 128. Both the
    // 64-channel (M=256) and 128-channel (M=512) metadata tiles are full.
    static constexpr bool packed_siglip =
        PackedSums && G == 1 && (T == 64 || T == 128) && Panels == 2 && S == 4 && Flip && MetaGroups == siglip_groups;
    // At M256 all nine decoded weight tiles fit. Activation and scale
    // operands still recycle on the original four-stage schedule.
    static constexpr bool keep_weights = packed_siglip && T == 64;
    static constexpr bool single_output_box(bool prime) {
        return prime && Flip && G == 1 && T == 64 && Panels == 2 && MetaGroups == siglip_groups;
    }
    // For a full SigLIP cluster, stage all nine groups as three independent
    // K384 transactions. Each decode warp owns one eight-row weight stripe.
    template <bool Prime> static constexpr bool stage_input_sums =
        Prime && MetaGroups == siglip_groups &&
        (G == 2 || (T == 64 && Panels == 2));
    using InputSums = SiglipInputSums<Panels, St::tokens>;
    template <bool Prime, bool SeparateMetaIssuer> static constexpr int correction_workers =
        SeparateMetaIssuer ? 96 : stage_input_sums<Prime> ? 160 : correction_threads;
    template <bool Integer, bool Immediate = false, bool Prime = false> static constexpr int decoder_count() {
        // Deep token-major schedules assign one warp to each 8-row stripe.
        if constexpr (Immediate || stage_input_sums<Prime>) return St::weights * 4;
        if constexpr (Integer && G == 2 && (MetaGroups == siglip_groups || MetaGroups == 16))
            return St::weights * 4;
        return St::workers;
    }
    template <int Q, bool Integer, bool Split = false, bool PrefixMap = false> using Raw = PlaneRing<St::weights / (Split ? 2 : 1), (Q == 0 ? 1 : Q),
        (PrefixMap ? 2 : Integer && G == 2 && MetaGroups == siglip_groups && Q == 3 ? 3 : Q >= 3 ? 1 : 2), keep_weights>;
    // At most sixteen groups occupy one K16 half of the 64-byte operand.
    // The correction's other operand fits in the unused K16 half.
    static constexpr bool folded = !PackedSums && Flip && MetaGroups <= 16 && St::weights <= St::tokens;
    union {
        St ring[S];
        struct alignas(1024) {
            uint32_t a[Panels][128][32], b[T / G][32];
        } correction;
        __nv_bfloat16 output[Flip ? 1 : T][128];
        __nv_bfloat16 output_tile[Flip ? Panels : 1][Flip ? T / 64 : 2][Flip ? 128 : T][64];
    };
    alignas(128) half scale[St::meta_rows * MetaGroups], neg[St::meta_rows * MetaGroups];
    uint64_t full[S], ready[keep_weights ? siglip_groups : S], retired[S], meta, done, corr_ready, first_panel_done;
    uint32_t tmem;
    struct alignas(512) {
        __nv_bfloat16 sum[Early ? Panels : 1][Early ? St::tokens : 1][PackedSums ? 16 : 32];
        __nv_bfloat16 beta[Early && !folded ? St::weights : 1][32];
    } early;

    __device__ __forceinline__ __nv_bfloat16 *beta_row(int r) {
        if constexpr (folded)
            return early.sum[0][r];
        else
            return early.beta[r];
    }
};

#if !defined(__CUDA_ARCH__) || defined(__CUDA_ARCH_FEAT_SM110_ALL)
__device__ __forceinline__ void copy_meta(const void *src, void *dst, unsigned bytes, uint64_t *bar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];" ::"r"(
                     smem(dst)),
                 "l"(src), "r"(bytes), "r"(smem(bar))
                 : "memory");
}
// Bulk copies require a 16-byte source; sliced FP16 metadata in the C ABI
// can start on any two-byte boundary. Signal the same barrier in either case.
template <class Block>
__device__ __forceinline__ void stage_metadata(const MsGemm &g, Block &sh, int n0, int groups, int capacity) {
    if constexpr (Block::packed_siglip)
        groups = siglip_groups;
    const int count = Block::packed_siglip ? Block::St::meta_rows * siglip_groups :
                      max(0, min(capacity, (g.n + 7) / 8 * 8 - n0)) * groups;
    if (count && ((reinterpret_cast<uintptr_t>(g.scales) | reinterpret_cast<uintptr_t>(g.neg_sz)) & 15u)) {
        const size_t start = size_t(n0) * groups;
        for (int i = 0; i < count; ++i) {
            sh.scale[i] = static_cast<const half *>(g.scales)[start + i];
            sh.neg[i] = static_cast<const half *>(g.neg_sz)[start + i];
        }
        Bar::arrive(&sh.meta);
    } else {
        const unsigned bytes = count * sizeof(half);
        Tx::arrive_and_expect_tx(&sh.meta, 2 * bytes);
        if (count) {
            const size_t start = size_t(n0) * groups;
            copy_meta(static_cast<const half *>(g.scales) + start, sh.scale, bytes, &sh.meta);
            copy_meta(static_cast<const half *>(g.neg_sz) + start, sh.neg, bytes, &sh.meta);
        }
    }
}

template <int Rows, int Q, int Slots, bool KeepWeights>
__device__ __forceinline__ void load_prefix_box(PlaneRing<Rows,Q,Slots,KeepWeights> &ring, const PlaneMaps &maps,
                                                 int active, int chunk, int row_tile, int first_group = 0) {
    const int slot = chunk % Slots;
    Tx::arrive_and_expect_tx(&ring.full[slot], active * sizeof(ring.words[slot][0]));
    tma_load_4d<1,true>(&maps.plane[active - 1], ring.words[slot], &ring.full[slot],
                        0, (chunk * Q + first_group) * 2, row_tile, 0);
}

template <int Rows, int Q, int Slots>
__device__ __forceinline__ void prime_siglip_w2(PlaneRing<Rows,Q,Slots,true> &raw, const PlaneMaps &maps, int row_tile) {
    // Each compact page is the one-plane view of the same Q2 tensor map.
    // The final box uses the tensor map's K bound to zero-fill group nine.
#pragma unroll
    for (int page = 0; page < raw.w2_pages; ++page) Bar::init(&raw.full[page], 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll
    for (int page = 0; page < raw.w2_pages; ++page) {
        Tx::arrive_and_expect_tx(&raw.full[page], sizeof(raw.w2_words[page]));
        tma_load_4d<1,true>(&maps.plane[0], raw.w2_words[page], &raw.full[page], 0, page * Q * 2, row_tile, 0);
    }
}

template <int P, bool Atom32 = false, bool PrefixMap = false, int Rows, int Q, int Slots, bool KeepWeights>
__device__ __forceinline__ void load_planes(PlaneRing<Rows, Q, Slots, KeepWeights> &ring, const PlaneMaps &maps,
                                             int chunk, int row_tile, int first_group = 0) {
    const int slot = chunk % ring.slots;
    if constexpr (PrefixMap) {
        load_prefix_box(ring, maps, P, chunk, row_tile, first_group);
    } else {
        Tx::arrive_and_expect_tx(&ring.full[slot], P * sizeof(ring.words[slot][0]));
#pragma unroll
        for (int p = 0; p < P; ++p) {
            if constexpr (Atom32)
                tma_load_3d(&maps.plane[p], ring.words[slot][p], &ring.full[slot], 0, (chunk * Q + first_group) * 2, row_tile);
            else
                tma_load_2d(&maps.plane[p], ring.words[slot][p], &ring.full[slot], chunk * Q * 64, row_tile);
        }
    }
}

// Copy a completed, contiguous 64-row UMMA operand to the partner CTA.
__device__ __forceinline__ void copy_half(const void *src, unsigned bytes, int peer, uint64_t *barrier) {
    const auto dst = smem(__cluster_map_shared_rank(src, peer));
    const auto mbar = smem(__cluster_map_shared_rank(barrier, peer));
    asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes "
                 "[%0], [%1], %2, [%3];"
                 :: "r"(dst), "r"(smem(src)), "r"(bytes), "r"(mbar) : "memory");
}

template <int G> __device__ __forceinline__ void ready(uint64_t *bar) {
    __syncwarp();
    if ((threadIdx.x & 31) == 0) {
        if constexpr (G == 1)
            Bar::arrive(bar);
        else
            Bar::arrive(bar, 0u, 1u);
    }
}
template <int G, int T> __device__ __forceinline__ void correct_mma(uint32_t d, uint64_t a, uint64_t b) {
    constexpr uint32_t desc = (1u << 4) | (2u << 7) | (2u << 10) | ((T / 8) << 17) | (G << 27);
    if constexpr (G == 1)
        asm volatile("{.reg .pred p; setp.eq.u32 p,0,0; tcgen05.mma.cta_group::1.kind::tf32 "
                     "[%0],%1,%2,%3,{%4,%4,%4,%4},p;}" ::"r"(d),
                     "l"(a), "l"(b), "r"(desc), "r"(0u)
                     : "memory");
    else
        asm volatile("{.reg .pred p; setp.eq.u32 p,0,0; tcgen05.mma.cta_group::2.kind::tf32 "
                     "[%0],%1,%2,%3,{%4,%4,%4,%4,%4,%4,%4,%4},p;}" ::"r"(d),
                     "l"(a), "l"(b), "r"(desc), "r"(0u)
                     : "memory");
}

__device__ __forceinline__ void store_bf16x4(void *dst, float a, float b, float c, float d) {
    const auto x = __floats2bfloat162_rn(a, b), y = __floats2bfloat162_rn(c, d);
    *static_cast<uint2 *>(dst) = make_uint2(*reinterpret_cast<const uint32_t *>(&x), *reinterpret_cast<const uint32_t *>(&y));
}

template <bool Local = false, int G, int T, int Panels, int S, bool Flip, int MetaGroups, bool Early, bool PackedSums>
__device__ __forceinline__ void pack_sums(const MsGemm &g, Shared<G, T, Panels, S, Flip, MetaGroups, Early, PackedSums> &sh,
                                          int m0, int rank, int groups, int worker, int workers,
                                          const float *input_sums) {
    constexpr int tokens = Stage<G, T, Panels, Flip>::tokens;
    const int chunks = groups <= 16 ? 4 : 8;
    for (int i = worker; i < Panels * tokens * chunks; i += workers) {
        const int row = i / chunks, j = (i % chunks) * 4, panel = row / tokens, r = row % tokens;
        const int token = m0 + (panel * G + rank) * tokens + r;
        float4 v{};
        if (token < g.m && j < groups) {
            const float *src = input_sums + size_t(Local ? row : token) * groups + j;
            if (j + 3 < groups && (reinterpret_cast<uintptr_t>(src) & 15u) == 0)
                v = *reinterpret_cast<const float4 *>(src);
            else {
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    if (j + c < groups) reinterpret_cast<float *>(&v)[c] = src[c];
            }
        }
        store_bf16x4(sh.early.sum[panel][r] + (j ^ ((r & 6) * 4)), v.x, v.y, v.z, v.w);
    }
}

template <int G, int T, int Panels, int S, bool Flip, int MetaGroups, bool Early, bool PackedSums>
__device__ __forceinline__ void pack_correction(const MsGemm &g, Shared<G, T, Panels, S, Flip, MetaGroups, Early, PackedSums> &sh,
                                                int n0, int m0, int rank, int groups,
                                                int worker, int workers, float center = 2.f,
                                                SiglipInputSums<Panels, Stage<G,T,Panels,Flip>::tokens> *input_sums = nullptr) {
    using Block = Shared<G, T, Panels, S, Flip, MetaGroups, Early, PackedSums>;
    using St = typename Block::St;
    constexpr int weights = St::weights;
    const int chunks = groups <= 16 ? 4 : 8;
    if constexpr (!PackedSums) {
        if (input_sums) {
            Bar::wait(&input_sums->full, 0);
            pack_sums<true>(g, sh, m0, rank, groups, worker, workers, input_sums->values);
        } else {
            pack_sums(g, sh, m0, rank, groups, worker, workers, g.fp4_group_sums);
        }
    }
    Bar::wait(&sh.meta, 0);
    for (int i = worker; i < weights * chunks; i += workers) {
        const int r = i / chunks, j = (i % chunks) * 4;
        const int local = (Flip ? rank * weights : 0) + r;
        float4 v{};
        if (j < groups && (Block::packed_siglip || n0 + local < g.n)) {
            const int idx = local * groups + j;
#pragma unroll
            for (int c = 0; c < 4; ++c)
                if (j + c < groups)
                    reinterpret_cast<float *>(&v)[c] = fmaf(center, float(sh.scale[idx+c]), float(sh.neg[idx+c]));
        }
        constexpr int beta_k = Block::folded ? 16 : 0;
        store_bf16x4(sh.beta_row(r) + ((beta_k + j) ^ ((r & 6) * 4)), v.x, v.y, v.z, v.w);
    }
    tma_fence_async_shared();
}

template <int G, int T>
__device__ __forceinline__ void add_bf16(uint32_t d, uint64_t a, uint64_t b) {
    constexpr uint32_t desc = (1u << 4) | (1u << 7) | (1u << 10) | ((T / 8) << 17) | (G << 27);
    if constexpr (G == 1)
        asm volatile("{.reg .pred p; setp.eq.u32 p,0,0; tcgen05.mma.cta_group::1.kind::f16 "
                     "[%0],%1,%2,%3,{%4,%4,%4,%4},p;}" ::"r"(d), "l"(a), "l"(b), "r"(desc), "r"(0u) : "memory");
    else
        asm volatile("{.reg .pred p; setp.eq.u32 p,0,0; tcgen05.mma.cta_group::2.kind::f16 "
                     "[%0],%1,%2,%3,{%4,%4,%4,%4,%4,%4,%4,%4},p;}" ::"r"(d), "l"(a), "l"(b), "r"(desc), "r"(0u) : "memory");
}

// A short SigLIP projection fits all nine groups in the SM. The producers
// can fill three independent K384 batches without waiting for UMMA retirement.
template <int P, int G, int T, class Block>
__device__ void full_k(const MsGemm &g, const Maps &maps, Block &sh, int n0, int m0, int rank) {
    using St = typename Block::St;
    constexpr int groups = siglip_groups, batch = siglip_batch, warps = (siglip_threads - 64) / 32;
    constexpr int terms = P == 1 ? 1 : 2;
    const int tid = threadIdx.x;
    if (tid == 0) {
        stage_metadata(g, sh, n0, groups, T);
#pragma unroll
        for (int c = 0; c < groups / batch; ++c) {
            if (rank == 0)
                Tx::arrive_and_expect_tx(&sh.full[c], G * batch * (sizeof(St::x) + sizeof(St::sf_in)));
#pragma unroll
            for (int q = 0; q < batch; ++q) {
                const int kg = c * batch + q, row = m0 + rank * 128;
                auto &st = sh.ring[kg];
                tma_load_2d<1, false, G>(&maps.x, st.x[0], &sh.full[c], kg * 64, row);
                tma_load_2d<1, false, G>(&maps.sf, st.sf_in[0], &sh.full[c], kg * 256, row / 128);
            }
        }
    } else if (tid == 32 && rank == 0) {
        const uint32_t d = sh.tmem;
#pragma unroll
        for (int c = 0; c < groups / batch; ++c) {
            Bar::wait(&sh.full[c], 0);
            Bar::wait(&sh.ready[c], 0);
            tcgen05_fence_after_thread_sync();
#pragma unroll
            for (int q = 0; q < batch; ++q) {
                const int kg = c * batch + q;
                const uint32_t sf = d + T + kg * St::scale_cols;
                auto &st = sh.ring[kg];
#pragma unroll
                for (int term = 0; term < terms; ++term)
                    tcgen05_cp_scale<G>(sf + term * 4, st.weight_scale(term, 0));
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t sx = sf + 8 + 4 * h;
                    tcgen05_cp_scale<G>(sx, st.sf_in[0][0][h]);
#pragma unroll
                    for (int term = 0; term < terms; ++term)
                        tcgen05_mma_mxf4nvf4<T,16,true,G>(d,
                            tcgen05_smem_desc<64>(st.x[0][0] + h * 32),
                            tcgen05_smem_desc<64>(st.w[term][0] + h * 32), sx, sf + 4 * term,
                            0, kg || h || term);
                }
            }
        }
        add_bf16<G,T>(d, tcgen05_smem_desc<64>(sh.early.sum[0][0]),
                        tcgen05_smem_desc<64>(sh.beta_row(0) + 16));
        commit<G>(&sh.done);
    } else if (tid >= 64) {
        constexpr int workers = warps * 32;
        const int wi = tid - 64, warp = wi / 32, weight = n0 + rank * St::weights;
        const size_t stride = size_t((emboquant::effective_plane_rows(g.n, g.plane_rows) + 7) / 8) * groups * 64;
        pack_correction(g, sh, n0, m0, rank, groups, wi, workers);
#pragma unroll
        for (int c = 0; c < groups / batch; ++c) {
            for (int i = wi; i < T * batch; i += workers) {
                const int r = i / batch, kg = c * batch + i % batch;
                const int code = (r % 32) * 4 + r / 32;
                const float scale = n0 + r < g.n ? float(sh.scale[r * groups + kg]) : 0.f;
                auto &st = sh.ring[kg];
                auto sf = [](float x) { return uint32_t(__nv_fp8_e4m3(x).__x) * 0x01010101u; };
                st.weight_scale(0, 0)[code] = sf(scale * (P <= 2 ? 1.f : .5f));
                if constexpr (P > 1)
                    st.weight_scale(1, 0)[code] = sf(scale * (P == 2 ? .25f : .0625f));
            }
#pragma unroll
            for (int i = warp; i < St::weights / 8 * batch; i += warps) {
                const int tile = i / batch, kg = c * batch + i % batch;
                const int row = weight + tile * 8;
                const auto *src = static_cast<const uint32_t *>(g.planes) + (size_t(row / 8) * groups + kg) * 64;
                pack::unpack<P,true>(sh.ring[kg], src, stride, row < g.n, tile, {});
            }
            tma_fence_async_shared();
            ready<G>(&sh.ready[c]);
        }
    }
}

template <int P, class St>
__device__ __forceinline__ void store_register_pair(St &st, int tile, const emboquant::PlanePair<P> &pair) {
    const int side = (threadIdx.x >> 2) & 1;
    uint32_t own[P], other[P];
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const uint2 v = pair.words[p];
        own[p] = side ? v.y : v.x;
        other[p] = __shfl_xor_sync(0xffffffff, side ? v.x : v.y, 4);
    }
    pack::store_packed<P>(st, tile, pack::pack_terms<P, true, false, true>(own, other, {}));
}

// W4, W6 and W8 have identical MMA instructions after the decoder produces
// their two terms. Give their issuer one instruction body outside the route
// switch. W2 uses one E2M1 weight term with the same four-stage schedule.
template <bool TwoTerms, class Block>
__device__ __forceinline__ void issue_packed_siglip(Block &sh) {
    using St = typename Block::St;
    constexpr int width = St::weights;
    constexpr int panels = std::extent_v<decltype(St::x)>;
    constexpr int stages = std::extent_v<decltype(sh.ring)>;
    static_assert(Block::packed_siglip && siglip_groups == 2 * stages + 1);
    const uint32_t tmem = sh.tmem;
    const uint64_t ring = tcgen05_smem_desc<64>(sh.ring);
    auto issue_group = [&](int slot, int phase, bool accumulate, bool retire, bool last) {
        const int group = last ? siglip_groups - 1 : phase * stages + slot;
        Bar::wait(&sh.full[slot], phase);
        Bar::wait(&sh.ready[Block::keep_weights ? group : slot], Block::keep_weights ? 0 : phase);
        tcgen05_fence_after_thread_sync();
        auto &st = sh.ring[slot];
        const uint32_t sw = tmem + width * panels + slot * St::scale_cols;
        tcgen05_cp_scale<1>(sw, st.weight_scale(0, 0));
        if constexpr (TwoTerms) tcgen05_cp_scale<1>(sw + 4, st.weight_scale(1, 0));
        const uint64_t base = ring + slot * sizeof(St) / 16;
        uint64_t weights = base + offsetof(St, w) / 16;
        if constexpr (Block::keep_weights) {
            using Raw = typename Block::template Raw<2, true>;
            auto *raw = reinterpret_cast<Raw *>(&sh + 1);
            if (group >= stages) weights = tcgen05_smem_desc<64>(raw->extra_weights[group - stages]);
        }
#pragma unroll
        for (int panel = 0; panel < panels; ++panel) {
            const uint32_t dest = tmem + panel * width;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t sx = sw + 8 + (2 * panel + h) * 4;
                tcgen05_cp_scale<1>(sx, st.sf_in[panel][0][h]);
                const uint64_t x = base + (offsetof(St, x) + panel * sizeof(st.x[0]) + h * 32) / 16;
                const uint64_t w = weights + h * 32 / 16;
                tcgen05_mma_mxf4nvf4<width, 16, true, 1, false, TwoTerms>(dest, x, w, sx, sw, 0, accumulate || h);
                if constexpr (TwoTerms)
                    tcgen05_mma_mxf4nvf4<width, 16, true, 1, false, true>(
                        dest, x, w + sizeof(st.w[0]) / 16, sx, sw + 4, 0, true);
            }
            if (last) {
                if (panel == 0) {
                    Bar::wait(&sh.corr_ready, 0);
                    tcgen05_fence_after_thread_sync();
                }
                add_bf16<1, width>(dest, tcgen05_smem_desc<32>(sh.early.sum[panel][0]),
                                   tcgen05_smem_desc<64>(sh.beta_row(0)));
                commit<1>(panel == 0 ? &sh.first_panel_done : &sh.done);
            }
        }
        if (retire) commit<1>(&sh.retired[slot]);
    };
    // Two laps give the inner loop constant slot addresses. Only slot zero
    // is reused after the second lap, for group eight and both panel commits.
#pragma unroll 1
    for (int lap = 0; lap < 2; ++lap) {
#pragma unroll
        for (int slot = 0; slot < stages; ++slot)
            issue_group(slot, lap, lap || slot, lap == 0 || slot == 0, false);
    }
    issue_group(0, 0, true, false, true);
}

// Two consecutive stage slots consume the two groups in one raw page.
template <int P, int Slot, bool Last = false, class Block, class Raw>
__device__ __forceinline__ void decode_packed_siglip_group(Block &sh, Raw &raw, int tile, int phase,
                                                         pack::Dictionary dict) {
    constexpr int groups_per_page = std::extent_v<decltype(raw.words), 3>;
    constexpr int stripes = std::extent_v<decltype(raw.words), 2>;
    constexpr int page = Slot / groups_per_page, group = Slot % groups_per_page;
    static_assert(Block::packed_siglip && Raw::slots == 2 && groups_per_page == 2);
    static_assert(!Last || Slot == 0);
    constexpr int stages = std::extent_v<decltype(sh.ring)>;
    const int kg = Last ? siglip_groups - 1 : phase * stages + Slot;
    constexpr bool w2_pages = Block::keep_weights && P == 1;
    if constexpr (group == 0)
        Bar::wait(&raw.full[w2_pages ? kg / groups_per_page : page], w2_pages || Last ? 0 : phase);
    if constexpr (!Block::keep_weights) {
        if constexpr (Last) Bar::wait(&sh.retired[Slot], 1);
        else if (phase != 0) Bar::wait(&sh.retired[Slot], 0);
    }
    constexpr bool independent_w4 = P == 2;
    static_assert(stripes % siglip_decoder_warps == 0);
    // Each warp owns one eight-channel stripe at T64 and two at T128.
    // Release the raw page once per warp after its last stripe has loaded.
#pragma unroll
    for (int i = 0; i < stripes / siglip_decoder_warps; ++i) {
        const int stripe = tile + i * siglip_decoder_warps;
        const uint32_t *words;
        if constexpr (w2_pages) words = raw.w2_words[kg / groups_per_page][stripe][group];
        else words = raw.words[page][0][stripe][group];
        auto unpack = [&](auto &dest) {
            pack::unpack<P, true, true, true, true, independent_w4>(
                dest, words, stripes * groups_per_page * 64, true, stripe, dict, stripe * groups_per_page + group);
        };
        if constexpr (Block::keep_weights) {
            typename Raw::WeightView dest{kg < stages ? sh.ring[Slot].w : raw.extra_weights[kg - stages]};
            unpack(dest);
        } else {
            unpack(sh.ring[Slot]);
        }
    }
    if constexpr (!w2_pages && (group + 1 == groups_per_page || Last)) ready<1>(&raw.free[page]);
    tma_fence_async_shared();
    ready<1>(&sh.ready[Block::keep_weights ? kg : Slot]);
}

template <int Slot, bool Last = false, class Block>
__device__ __forceinline__ void stage_packed_siglip_w4_scales(Block &sh, int worker, int phase) {
    using St = typename Block::St;
    constexpr int stages = std::extent_v<decltype(sh.ring)>;
    static_assert(Block::packed_siglip && stages == 4 && St::weight_parts == 1);
    static_assert(!Last || Slot == 0);
    const int group = Last ? siglip_groups - 1 : phase * stages + Slot;
    if constexpr (Last)
        Bar::wait(&sh.retired[Slot], 1);
    else if (phase != 0)
        Bar::wait(&sh.retired[Slot], 0);
    auto &st = sh.ring[Slot];
    for (int row = worker; row < 128; row += 64) {
        const float scale = row < St::meta_rows ? float(sh.scale[row * siglip_groups + group]) : 0.f;
        unsigned short scales;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;"
            : "=h"(scales) : "f"(scale * .5f), "f"(scale * .25f));
        const int idx = (row % 32) * 4 + row / 32;
        st.weight_scale(0, 0)[idx] = (scales & 255u) * 0x01010101u;
        st.weight_scale(1, 0)[idx] = (scales >> 8) * 0x01010101u;
    }
    tma_fence_async_shared();
    ready<1>(&sh.ready[Block::keep_weights ? group : Slot]);
}

template <int P, int Q, bool Stream, bool Integer, bool SeparateCorrection, int C, bool Prime, bool DirectFirst, bool SeparateMetaIssuer, bool UsePhased, bool Lift, int G, int T, int Panels, int S, bool Flip, int MetaGroups, bool Early, bool PackedSums>
__device__ void mainloop(const MsGemm &g, const KernelMaps<Q> &maps, Shared<G, T, Panels, S, Flip, MetaGroups, Early, PackedSums> &sh, int n0, int m0,
                         int rank, int groups, float lift) {
    using St = Stage<G, T, Panels, Flip>;
    using Block = Shared<G, T, Panels, S, Flip, MetaGroups, Early, PackedSums>;
    constexpr bool split = C != G, phased = UsePhased && Block::packed_siglip;
    constexpr int W = Block::template decoder_count<Integer, SeparateCorrection && !split && Q != 2, Prime>();
    static_assert(!split || (C == 2 && G == 1 && T == 128 && Flip && SeparateCorrection));
    constexpr int scale_threads = Integer || (!Flip && !Stream) ? 64 : 32;
    // This tail of the dynamic shared allocation exists only for plane TMA.
    using Raw = typename Block::template Raw<Q, Integer, split, SeparateCorrection && Q == siglip_batch>;
    auto *raw = reinterpret_cast<Raw *>(&sh + 1);
    auto *local_decoded = reinterpret_cast<uint64_t *>(raw + 1);
    constexpr bool immediate = SeparateCorrection && Q == siglip_groups - 1;
    constexpr bool register_stream = SeparateCorrection && Q == 0;
    constexpr int batch = Q == siglip_groups ? siglip_batch : 1;
    static_assert(S % batch == 0);
    if constexpr (batch > 1 || SeparateCorrection)
        groups = siglip_groups;  // the batch launcher checks this before capture
    const int tid = threadIdx.x;
    const int warp_idx = tid / 32;
    const bool leader = warp_elect_leader();
    constexpr int first_raw_group = DirectFirst ? 1 : 0;
    constexpr int primed_boxes = DirectFirst ? 1 : Prime ? Raw::slots : 0;
    emboquant::PlanePair<P> first_pair;
    if constexpr (DirectFirst) {
        static_assert(Prime && G == 2 && Q == 2 && Integer && St::weights == W / 4);
        // These coalesced reads issue before the join, while independent warps
        // initialize the block and submit the K1/K2 TMA. Consume them afterward.
        if (tid >= 128 && tid < 128 + W)
            first_pair.load(g, n0 + rank * St::weights, tid - 128, 0, siglip_groups);
        synchronize<C>();
    }
    if constexpr (SeparateCorrection) {
        constexpr int first = 128 + W + (Q == 0 ? 0 : 32);
        // These warps own both correction operands. The K=0 scale producers
        // can start on metadata arrival without touching the FP32 group sums.
        constexpr int workers = Block::template correction_workers<Prime, SeparateMetaIssuer>;
        if (tid >= first && tid < first + workers) {
            typename Block::InputSums *sums = nullptr;
            if constexpr (!PackedSums && Block::template stage_input_sums<Prime>)
                if ((reinterpret_cast<uintptr_t>(g.fp4_group_sums) & 15u) == 0)
                    sums = reinterpret_cast<typename Block::InputSums *>(raw + 1);
            constexpr float center = P == 1 ? 2.f : P == 2 ? 2.125f : P == 3 ? 2.03125f : 2.25f;
            pack_correction(g, sh, n0, m0, rank, groups, tid - first, workers, center, sums);
            ready<G>(&sh.corr_ready);
        }
    } else if constexpr (Stream) {
        // Six warps fill the correction operand while the two TMA issuers
        // prime their independent rings. Active beta elements are produced
        // with the matching weight scale below.
        constexpr int sum_threads = 192;
        if (groups <= 32 && tid >= 64 && tid < 64 + sum_threads) {
            const int worker = tid - 64;
            pack_sums(g, sh, m0, rank, groups, worker, sum_threads, g.fp4_group_sums);
            const int pad = (-groups) & 15;
            for (int i = worker; i < St::weights * pad; i += sum_threads) {
                const int r = i / pad;
                const int j = groups + i % pad + (sh.folded ? 16 : 0);
                sh.beta_row(r)[j ^ ((r & 6) * 4)] = __float2bfloat16_rn(0.f);
            }
            tma_fence_async_shared();
            ready<G>(&sh.corr_ready);
        }
    }
    if (warp_idx == 0 && leader) {
        if (!SeparateCorrection && groups <= 32) stage_metadata(g, sh, n0, groups, St::meta_rows);
        const int row_tile = (n0 + (Flip ? rank * St::weights : 0)) / 8;
        if constexpr (Q != 0 && !Stream) {
            // Prime the weight stream before activation TMA. The decode warps
            // release a raw slot after consuming its last group.
#pragma unroll
            for (int chunk = 0; chunk < Raw::slots; ++chunk)
                if (chunk * Q < groups)
                    load_planes<P>(*raw, maps, chunk, row_tile);
        }
        for (int kg = 0; kg < groups; ++kg) {
            if constexpr (Q != 0 && !Stream) {
                if (kg && kg % Q == 0) {
                    const int consumed = kg / Q - 1;
                    const int next = consumed + Raw::slots;
                    if (next * Q < groups) {
                        Bar::wait(&raw->free[consumed % Raw::slots], (consumed / Raw::slots) & 1);
                        load_planes<P>(*raw, maps, next, row_tile);
                    }
                }
            }
            int s = kg % S;
            if (kg >= S && kg % batch == 0)
                Bar::wait(&sh.retired[s / batch], (kg / S - 1) & 1);
            auto &st = sh.ring[s];
            // Direct both cluster members' transactions to the issuing CTA.
            // Remapped token scales instead require each CTA's local barrier.
            constexpr int tx_group = St::remap ? 1 : G;
            if (kg % batch == 0 && (tx_group == 1 || rank == 0))
                Tx::arrive_and_expect_tx(&sh.full[s / batch], tx_group * batch * (sizeof(st.x) + sizeof(st.sf_in)));
#pragma unroll
            for (int panel = 0; panel < Panels; ++panel) {
                int base = m0 + panel * (Flip ? 128 * G : T);
                int local = base + rank * St::tokens;
                tma_load_2d<1, false, tx_group>(&maps.x, st.x[panel], &sh.full[s / batch], kg * 64, local);
                tma_load_2d<1, false, tx_group>(&maps.sf, st.sf_in[panel], &sh.full[s / batch], kg * 256, (Flip ? local : base) / 128);
            }
        }
    } else if (Stream && Q != 0 && warp_idx == (128 + W) / 32 && leader) {
        if constexpr (Stream && Q != 0 && !(Block::keep_weights && P == 1)) {
            // This producer owns the raw weight ring. Waiting for decode here
            // leaves the activation producer free to fill the operand stages.
            const int row = (n0 + (split ? (int(blockIdx.x) % C) * (St::weights / 2) : Flip ? rank * St::weights : 0)) / 8;
            if constexpr (immediate) {
                // All remaining eight groups arrive in a single transaction per
                // active plane while the decoders fetch group zero directly.
                load_planes<P, true>(*raw, maps, 0, row, 1);
            } else {
                for (int chunk = primed_boxes; first_raw_group + chunk * Q < groups; ++chunk) {
                    if (chunk >= Raw::slots)
                        Bar::wait(&raw->free[chunk % Raw::slots], (chunk / Raw::slots - 1) & 1);
                    load_planes<P, true, Prime || (SeparateCorrection && Q == siglip_batch)>(
                        *raw, maps, chunk, row, first_raw_group);
                }
            }
        }
    } else if (split && warp_idx == (128 + W + 32 + correction_threads) / 32 && leader) {
        const int cluster_rank = int(blockIdx.x) % C;
        constexpr unsigned bytes = sizeof(St::w[0]) / 2;
        for (int kg = 0; kg < groups; ++kg) {
            const int s = kg % S;
            Bar::wait(&local_decoded[s], (kg / S) & 1);
            // This arrival also publishes completion of the local half. Any
            // stage recycle waits until both CTAs have consumed the full tile.
            Tx::arrive_and_expect_tx(&sh.ready[s], (P == 1 ? 1 : 2) * bytes);
            auto &st = sh.ring[s];
            const int first = cluster_rank * (St::weights / 2);
            copy_half(st.w[0][first], bytes, cluster_rank ^ 1, &sh.ready[s]);
            if constexpr (P > 1)
                copy_half(st.w[1][first], bytes, cluster_rank ^ 1, &sh.ready[s]);
        }
    } else if (!phased && warp_idx == 1 && leader && rank == 0) {
        const uint32_t tmem = sh.tmem;
        const uint64_t operand_base = tcgen05_smem_desc<64>(sh.ring);
        constexpr int terms = P == 1 ? 1 : 2;
        auto correct_panel = [&](int panel, int j) {
            const auto x = tcgen05_smem_desc<PackedSums ? 32 : 64>(sh.early.sum[panel][0] + j);
            const auto w = tcgen05_smem_desc<64>(sh.beta_row(0) + (sh.folded ? 16 : 0) + j);
            add_bf16<G, T>(tmem + panel * T, Flip ? x : w, Flip ? w : x);
        };
        auto issue_group = [&](int kg) {
            int s = kg % S;
            auto &st = sh.ring[s];
            const uint32_t sw = tmem + T * Panels + s * St::scale_cols;
            if (kg % batch == 0) {
                if constexpr (!St::remap)
                    Bar::wait(&sh.full[s / batch], (kg / S) & 1);
                Bar::wait(&sh.ready[s / batch], (kg / S) & 1);
                tcgen05_fence_after_thread_sync();
            }
#pragma unroll
            for (int term = 0; term < terms; ++term) {
#pragma unroll
                for (int part = 0; part < St::weight_parts; ++part)
                    tcgen05_cp_scale<G>(sw + 4 * (term * St::weight_parts + part), st.weight_scale(term, part));
            }
#pragma unroll
            for (int panel = 0; panel < Panels; ++panel) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t sx = sw + 8 * St::weight_parts + (2 * panel + h) * (4 * St::parts);
#pragma unroll
                    for (int part = 0; part < St::parts; ++part) {
                        auto *src = st.sf_in[panel][part][h];
                        if constexpr (St::remap) {
                            if (((m0 + panel * T) & 127) != 0)
                                src = st.remapped_scale(panel, part, h);
                        }
                        tcgen05_cp_scale<G>(sx + 4 * part, src);
                    }
#pragma unroll
                    for (int term = 0; term < terms; ++term) {
                        const uint64_t desc = operand_base + (s * sizeof(St) + h * 32) / 16;
                        const uint64_t w = desc + (offsetof(St, w) + term * sizeof(st.w[0])) / 16;
                        const uint64_t x = desc + (offsetof(St, x) + panel * sizeof(st.x[0])) / 16;
                        tcgen05_mma_mxf4nvf4<T, 16, true, G, Integer && !Flip && (P > 1), Integer && Flip && (P > 1)>(tmem + panel * T, Flip ? x : w, Flip ? w : x,
                                                             Flip ? sx : sw + 4 * St::weight_parts * term,
                                                             Flip ? sw + 4 * St::weight_parts * term : sx, 0, kg || h || term);
                    }
                }
                if constexpr (SeparateMetaIssuer) {
                    if (panel == 0 && kg + 1 == siglip_groups) {
                        Bar::wait(&sh.corr_ready, 0);
                        tcgen05_fence_after_thread_sync();
                        correct_panel(0, 0);
                        commit<1>(&sh.first_panel_done);
                    }
                }
            }
            if ((kg + 1) % batch == 0) {
                // Only recycled stages need a separate retirement on these paths.
                // The final groups are covered by sh.done.
                if (!(immediate || register_stream || (Prime && G == 2)) || split || kg + S < groups + batch - 1)
                    commit<G>(&sh.retired[s / batch]);
                if constexpr (split) {
                    const auto peer = __cluster_map_shared_rank(&sh.retired[s], (blockIdx.x % C) ^ 1);
                    tcgen05_commit<1>(smem(peer));
                }
            }
        };
        if constexpr (SeparateCorrection && G == 1 &&
                      (Q == siglip_batch || (Q == siglip_groups - 1 && C == 1 && T == 128 && Panels == 2))) {
            // Keep the 16-warp decoder's one-SM issuer from hoisting all
            // nine operand descriptors past the available register budget.
#pragma unroll 1
            for (int kg = 0; kg < groups; ++kg) issue_group(kg);
        } else {
            for (int kg = 0; kg < groups; ++kg) issue_group(kg);
        }
        if constexpr (Flip || Stream) {
            if (groups <= 32) {
                Bar::wait(&sh.corr_ready, 0);
                tcgen05_fence_after_thread_sync();
#pragma unroll
                for (int panel = SeparateMetaIssuer ? 1 : 0; panel < Panels; ++panel)
                    for (int j = 0; j < groups; j += 16)
                        correct_panel(panel, j);
                commit<G>(&sh.done);
            }
        }
    } else if (Flip && !Stream && warp_idx == 3) {
        if constexpr (Flip || Stream)
            if (groups <= 32) {
                pack_correction(g, sh, n0, m0, rank, groups, tid & 31, 32);
                ready<G>(&sh.corr_ready);
            }
    } else if (tid >= 64 && tid < 64 + scale_threads) {
        if (groups <= 32)
            Bar::wait(&sh.meta, 0);
        if constexpr (phased && P == 2) {
            static_assert(Prime && Integer && SeparateCorrection && scale_threads == 64 && batch == 1);
            const int worker = tid - 64;
#pragma unroll 1
            for (int phase = 0; phase < 2; ++phase) {
                stage_packed_siglip_w4_scales<0>(sh, worker, phase);
                stage_packed_siglip_w4_scales<1>(sh, worker, phase);
                stage_packed_siglip_w4_scales<2>(sh, worker, phase);
                stage_packed_siglip_w4_scales<3>(sh, worker, phase);
            }
            stage_packed_siglip_w4_scales<0, true>(sh, worker, 2);
        } else {
            for (int kg = 0; kg < groups; ++kg) {
                int s = kg % S;
                if (kg >= S && kg % batch == 0)
                    Bar::wait(&sh.retired[s / batch], (kg / S - 1) & 1);
                auto &st = sh.ring[s];
                for (int r = tid - 64; r < 128 * St::weight_parts; r += scale_threads) {
                    float scale = 0;
                    if (r < St::meta_rows && (Block::packed_siglip || r + n0 < g.n)) {
                        scale = groups <= 32
                                    ? float(sh.scale[r * groups + kg])
                                    : float(static_cast<const half *>(g.scales)[size_t(n0 + r) * groups + kg]);
                    }
                    if constexpr (Stream && !SeparateCorrection) {
                        const int local = r - (Flip ? rank * St::weights : 0);
                        if (groups <= 32 && unsigned(local) < St::weights) {
                            constexpr float center = !Integer || P == 1 ? 2.f :
                                P == 2 ? 2.125f : P == 3 ? 2.03125f : 2.25f;
                            const float neg = n0 + r < g.n ? float(sh.neg[r * groups + kg]) : 0.f;
                            const int j = (sh.folded ? 16 : 0) + kg;
                            sh.beta_row(local)[j ^ ((local & 6) * 4)] =
                                __float2bfloat16_rn(fmaf(center, scale, neg) * (Lift ? lift : 1.f));
                        }
                    }
                    if constexpr (Lift) scale *= lift;
                    constexpr float high_scale = P == 1 || (!Integer && P == 2) ? 1.f : .5f;
                    const int idx = (r % 32) * 4 + (r % 128) / 32;
                    constexpr float low_scale = P == 2 ? .25f : Integer && P == 4 ? pack::w8_low_scale : .0625f;
                    if constexpr (Prime && P >= 2) {
                        unsigned short scales;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;"
                            : "=h"(scales) : "f"(scale * high_scale), "f"(scale * low_scale));
                        st.weight_scale(0, r / 128)[idx] = (scales & 255u) * 0x01010101u;
                        st.weight_scale(1, r / 128)[idx] = (scales >> 8) * 0x01010101u;
                    } else {
                        st.weight_scale(0, r / 128)[idx] = uint32_t(__nv_fp8_e4m3(scale * high_scale).__x) * 0x01010101u;
                        if constexpr (P >= 2)
                            st.weight_scale(1, r / 128)[idx] = uint32_t(__nv_fp8_e4m3(scale * low_scale).__x) * 0x01010101u;
                    }
                }
                if constexpr (St::remap) {
                    Bar::wait(&sh.full[s], (kg / S) & 1);
#pragma unroll
                    for (int panel = 0; panel < Panels; ++panel) {
                        const int base = m0 + panel * T;
                        // Both CTAs loaded this same token-scale tile. At a 128-token
                        // boundary its two K64 blocks are already in TCGen05 order.
                        if ((base & 127) == 0)
                            continue;
                        for (int j = tid - 64; j < St::parts * 128; j += scale_threads) {
                            int part = j / 128, code = j % 128;
                            int token = part * 128 + code / 4 + (code % 4) * 32;
                            int row = base + token;
#pragma unroll
                            for (int h = 0; h < 2; ++h)
                                st.remapped_scale(panel, part, h)[code] = token < T && row < g.m
                                                                    ? st.sf_in[panel][row / 128 - base / 128][h]
                                                                              [(row % 32) * 4 + (row % 128) / 32]
                                                                    : 0;
                        }
                    }
                }
                if ((kg + 1) % batch == 0) {
                    tma_fence_async_shared();
                    ready<G>(&sh.ready[Block::keep_weights ? kg : s / batch]);
                }
            }
        }
    } else if (tid >= 128 && tid < 128 + W) {
        constexpr int warps = W / 32;
        const int warp = (tid - 128) / 32;
        auto dict = pack::load_dictionary<P>(std::make_integer_sequence<int, P == 4 ? 64 : P == 3 ? 16 : 1>{});
        if constexpr (phased) {
            static_assert(W / 32 == siglip_decoder_warps && S == 4 && Q == 2 && batch == 1 &&
                          siglip_groups == 2 * S + 1 && Prime && Stream && Integer && !DirectFirst && !split);
            // Keep the four slot addresses constant over two laps. Group
            // eight reuses slot zero and completes the final partial raw pair.
#pragma unroll 1
            for (int phase = 0; phase < 2; ++phase) {
                decode_packed_siglip_group<P, 0>(sh, *raw, warp, phase, dict);
                decode_packed_siglip_group<P, 1>(sh, *raw, warp, phase, dict);
                decode_packed_siglip_group<P, 2>(sh, *raw, warp, phase, dict);
                decode_packed_siglip_group<P, 3>(sh, *raw, warp, phase, dict);
            }
            decode_packed_siglip_group<P, 0, true>(sh, *raw, warp, 2, dict);
            return;
        }
        constexpr int rows = St::weights / (split ? 2 : 1);
        const int tile_offset = split ? (int(blockIdx.x) % C) * (rows / 8) : 0;
        const int base_row = n0 + (Flip ? rank * St::weights : 0) + tile_offset * 8;
        const size_t stride = size_t((emboquant::effective_plane_rows(g.n, g.plane_rows) + 7) / 8) * groups * 64;
        constexpr bool parallel = Stream || !Flip || T >= 128 || Panels > 1;
        emboquant::PlanePair<P> next, following;
        const int pair = tid - 128;
        if constexpr (register_stream) {
            static_assert(rows == warps * 8 && MetaGroups == siglip_groups);
            next.load(g, base_row, pair, 0, siglip_groups);
            following.load(g, base_row, pair, 1, siglip_groups);
        }
        for (int kg = 0; kg < groups; ++kg) {
            emboquant::PlanePair<P> current;
            const int raw_group = kg - first_raw_group;
            if constexpr (register_stream) {
                current = next;
                next = following;
                if (kg + 2 < siglip_groups) following.load(g, base_row, pair, kg + 2, siglip_groups);
            }
            if constexpr (immediate) {
                if (kg == 1) Bar::wait(&raw->full[0], 0);
            } else if constexpr (Q != 0) {
                const int chunk = raw_group / Q;
                if (raw_group >= 0 && raw_group % Q == 0)
                    Bar::wait(&raw->full[chunk % Raw::slots], (chunk / Raw::slots) & 1);
            }
            int s = kg % S;
            if (kg >= S && kg % batch == 0)
                Bar::wait(&sh.retired[s / batch], (kg / S - 1) & 1);
#pragma unroll
            for (int i = 0; i < rows / (8 * warps); ++i) {
                int tile = i * warps + warp;
                if constexpr (Q != 0) {
                    if constexpr (immediate) {
                        if (kg == 0) {
                            const int row = base_row + tile * 8;
                            const auto *src = static_cast<const uint32_t *>(g.planes) + size_t(row / 8) * groups * 64;
                            pack::unpack<P, true, false, false, Integer>(sh.ring[s], src, stride, true, tile_offset + tile, dict);
                        } else {
                            const int q = kg - 1;
                            const auto *src = raw->words[0][0][tile][q];
                            pack::unpack<P, true, true, true, Integer>(sh.ring[s], src, rows / 8 * Q * 64,
                                                                      true, tile_offset + tile, dict, tile * Q + q);
                        }
                    } else if (DirectFirst && kg == 0) {
                        store_register_pair(sh.ring[s], tile, first_pair);
                    } else {
                        const auto *src = raw->words[(raw_group / Q) % Raw::slots][0][tile][raw_group % Q];
                        pack::unpack<P, parallel, true, Stream, Integer>(sh.ring[s], src, rows / 8 * Q * 64,
                                                           true, tile, dict, tile * Q + raw_group % Q);
                    }
                } else if constexpr (register_stream) {
                    store_register_pair(sh.ring[s], tile, current);
                } else {
                    int first_row = base_row + tile * 8;
                    const auto *src = static_cast<const uint32_t *>(g.planes) +
                                      (size_t(first_row / 8) * groups + kg) * 64;
                    pack::unpack<P, parallel>(sh.ring[s], src, stride, first_row < g.n, tile, dict);
                }
            }
            if constexpr (Q != 0 && !immediate) {
                if (raw_group >= 0 && (raw_group % Q == Q - 1 || kg + 1 == groups))
                    ready<1>(&raw->free[(raw_group / Q) % Raw::slots]);
            }
            if ((kg + 1) % batch == 0) {
                tma_fence_async_shared();
                if constexpr (split)
                    ready<1>(&local_decoded[s]);
                else
                    ready<G>(&sh.ready[s / batch]);
            }
        }
    }
}

__device__ __forceinline__ uint32_t tf32(float v) {
    uint32_t result;
    asm("cvt.rn.tf32.f32 %0,%1;" : "=r"(result) : "f"(v));
    return result;
}

template <bool Sum, bool Lift>
__device__ __forceinline__ uint4 correction4(const MsGemm &g, const half *scale, const half *neg,
                                              int row, int kg, int groups, float center, float lift) {
    uint4 result{};
    if (row >= (Sum ? g.m : g.n) || kg >= groups)
        return result;
    size_t i = size_t(row) * groups + kg;
    if constexpr (!Sum) {
        if (!scale) {
            scale = static_cast<const half *>(g.scales) + i;
            neg = static_cast<const half *>(g.neg_sz) + i;
        }
    }
    const bool aligned = Sum ? (((reinterpret_cast<uintptr_t>(g.fp4_group_sums) + i * sizeof(float)) & 15u) == 0) :
                               (((reinterpret_cast<uintptr_t>(scale) | reinterpret_cast<uintptr_t>(neg)) & 7u) == 0);
    if (kg + 3 < groups && aligned) {
        if constexpr (Sum) {
            float4 v = *reinterpret_cast<const float4 *>(g.fp4_group_sums + i);
            return make_uint4(tf32(v.x), tf32(v.y), tf32(v.z), tf32(v.w));
        } else {
            uint2 a = *reinterpret_cast<const uint2 *>(scale), b = *reinterpret_cast<const uint2 *>(neg);
            auto beta = [center, lift](uint32_t a, uint32_t b) {
                float2 x = __half22float2(*reinterpret_cast<const half2 *>(&a));
                float2 y = __half22float2(*reinterpret_cast<const half2 *>(&b));
                return make_uint2(tf32(fmaf(center, x.x, y.x) * (Lift ? lift : 1.f)), tf32(fmaf(center, x.y, y.y) * (Lift ? lift : 1.f)));
            };
            uint2 lo = beta(a.x, b.x), hi = beta(a.y, b.y);
            return make_uint4(lo.x, lo.y, hi.x, hi.y);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (kg + j < groups) {
            float v;
            if constexpr (Sum)
                v = g.fp4_group_sums[i + j];
            else
                v = fmaf(center, float(scale[j]), float(neg[j])) * (Lift ? lift : 1.f);
            reinterpret_cast<uint32_t *>(&result)[j] = tf32(v);
        }
    }
    return result;
}

template <bool Lift, int G, int T, int Panels, int S, bool Flip, int MetaGroups, bool Early, bool PackedSums>
__device__ void fixup(const MsGemm &g, Shared<G, T, Panels, S, Flip, MetaGroups, Early, PackedSums> &sh, int n0, int m0, int rank,
                      int groups, float center, float lift) {
    auto &tile = sh.correction;
    static_assert(Flip || Panels == 1);
    // Reuse the same 32-group correction tile until all K groups have contributed.
    for (int first = 0; first < groups; first += 32) {
        for (int i = threadIdx.x; i < (128 * Panels + T / G) * 8; i += blockDim.x) {
            int r = i / 8, j = (i % 8) * 4, kg = first + j;
            bool a = r < 128 * Panels;
            int panel = a ? r / 128 : 0;
            int row = a ? r % 128 : r - 128 * Panels;
            uint4 v;
            if (a == Flip) {
                int token = Flip ? m0 + (panel * G + rank) * 128 + row : m0 + rank * (T / G) + row;
                v = correction4<true, Lift>(g, nullptr, nullptr, token, kg, groups, center, lift);
            } else {
                int local = row + (Flip ? rank * (T / G) : 0);
                size_t idx = size_t(local) * groups + kg;
                v = correction4<false, Lift>(g, groups <= 32 ? sh.scale + idx : nullptr,
                                      groups <= 32 ? sh.neg + idx : nullptr, n0 + local, kg, groups, center, lift);
            }
            auto *dst = a ? tile.a[panel][row] : tile.b[row];
            *reinterpret_cast<uint4 *>(dst + (j ^ ((row & 7) * 4))) = v;
        }
        tma_fence_async_shared();
        synchronize<G>();
        if (threadIdx.x / 32 == 0 && rank == 0 && warp_elect_leader()) {
            tcgen05_fence_after_thread_sync();
#pragma unroll
            for (int panel = 0; panel < Panels; ++panel)
                for (int j = 0; j < min(groups - first, 32); j += 8)
                    correct_mma<G, T>(sh.tmem + panel * T, tcgen05_smem_desc<128>(tile.a[panel][0] + j),
                                      tcgen05_smem_desc<128>(tile.b[0] + j));
            commit<G>(&sh.done);
        }
        Bar::wait(&sh.done, (first / 32) & 1);
        tcgen05_fence_after_thread_sync();
    }
}
#endif

#if !defined(__CUDA_ARCH__) || defined(__CUDA_ARCH_FEAT_SM110_ALL)
template <int Width, std::size_t... I>
__device__ __forceinline__ void read_columns(uint32_t addr, uint32_t (&v)[Width], std::index_sequence<I...>) {
    using namespace cute::SM100::TMEM::LOAD;
    using Op = std::conditional_t<Width == 32, SM100_TMEM_LOAD_32dp32b32x, SM100_TMEM_LOAD_32dp32b16x>;
    Op::copy(addr, v[I]...);
}

template <int T, int Threads, int Width, class Block>
__device__ __forceinline__ void store_plain(Block &sh, int panel) {
    const int tid = threadIdx.x;
    if (tid >= Threads)
        return;
    for (int j = (tid / 128) * Width; j < T; j += (Threads / 128) * Width) {
        uint32_t v[Width];
        const uint32_t column = sh.tmem + panel * T + j + ((tid & 96) << 16);
        read_columns(column, v, std::make_index_sequence<Width>{});
        tcgen05_wait_ld();
        auto *tile = sh.output_tile[panel][j / 64][tid % 128];
#pragma unroll
        for (int z = 0; z < Width; z += 8) {
            alignas(16) __nv_bfloat162 pairs[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                pairs[i] = __floats2bfloat162_rn(__uint_as_float(v[z + 2 * i]),
                                                  __uint_as_float(v[z + 2 * i + 1]));
            *reinterpret_cast<uint4 *>(tile + (((j + z) % 64) ^ ((tid & 7) * 8))) =
                *reinterpret_cast<const uint4 *>(pairs);
        }
    }
}

// Each lane receives adjacent channels from four 8-token matrices. Unlike
// the weight-major epilogue, these token-major accumulators store directly
// through non-transposed STSM into the 128-byte TMA swizzle.
template <int T, class Block>
__device__ __forceinline__ void store_siglip_panel(Block &sh, int panel, const CUtensorMap &output,
                                                   int first_channel, int first_token) {
    using Load = cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_16dp256b2x;
    const int tid = threadIdx.x;
    if (tid >= 128) return;
    const int warp_row = tid & 96;
    const int row = warp_row + (tid & 31) / 8 * 8 + (tid & 7);
#pragma unroll
    for (int col = 0; col < T; col += 16) {
        uint32_t v[2][8];
#pragma unroll
        for (int z = 0; z < 2; ++z) {
            const uint32_t addr = sh.tmem + panel * T + col + ((warp_row + z * 16) << 16);
            Load::copy(addr, v[z][0], v[z][1], v[z][2], v[z][3],
                       v[z][4], v[z][5], v[z][6], v[z][7]);
        }
        tcgen05_wait_ld();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t packed[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const auto *pair = &v[r / 2][h * 4 + (r % 2) * 2];
                auto bf = __floats2bfloat162_rn(__uint_as_float(pair[0]), __uint_as_float(pair[1]));
                packed[r] = *reinterpret_cast<const uint32_t *>(&bf);
            }
            auto *tile = sh.output_tile[panel][col / 64][row];
            st_shared<4>(smem(tile + (((col % 64) + h * 8) ^ ((row & 7) * 8))), packed);
        }
    }
    tma_fence_async_shared();
    asm volatile("bar.sync 1,128;" ::: "memory");
    if (!tid) {
#pragma unroll
        for (int h = 0; h < T / 64; ++h)
            tma_store_2d(sh.output_tile[panel][h], &output, first_channel + h * 64, first_token);
        tma_commit_store_group();
    }
}
#endif

template <int G, int T, int Panels, int S, bool Flip, int Q, bool Stream, bool Direct, int MetaGroups, bool Integer, bool SeparateCorrection, int C, bool Prime, bool DirectFirst, int MaxRegs, bool SeparateMetaIssuer, bool PackedSums, bool UsePhased, bool Lift, bool Gate>
__global__ __maxnreg__(MaxRegs) void kernel(const __grid_constant__ LaunchMaps<Q, Gate> maps,
                                            const __grid_constant__ MsGemm g) {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM110_ALL)
    __trap();
#else
    extern __shared__ __align__(1024) char storage[];
    using Block = Shared<G, T, Panels, S, Flip, MetaGroups, (Flip || Stream), PackedSums>;
    using St = typename Block::St;
    auto &sh = *reinterpret_cast<Block *>(storage);
    constexpr bool split = C != G, phased = UsePhased && Block::packed_siglip;
    constexpr int W = Block::template decoder_count<Integer, SeparateCorrection && !split && Q != 2, Prime>();
    constexpr int cols = static_next_power_of_2(T * Panels + S * St::scale_cols);
    constexpr bool FullK = Stream && Q == 0 && !SeparateCorrection;
    const int tid = threadIdx.x, rank = blockIdx.x % G, groups = (g.k + 127) / 128;
    constexpr int tile_m = Panels * (Flip ? 128 * G : T);
    const int cluster_m = tile_m * (split ? C : 1);
    const int mc = (g.m + cluster_m - 1) / cluster_m;
    const int tile = blockIdx.x / C;
    // Keep consecutive M tiles together so they share the compressed N tile.
    const int nt = Stream ? tile / mc : tile;
    const int mt = Stream ? tile % mc : int(blockIdx.y);
    const int n0 = nt * (Flip ? T : G * 128) + (Flip ? 0 : rank * 128);
    const int m0 = mt * cluster_m + (split ? int(blockIdx.x) % C * tile_m : 0);
    float lift = 1.f;
    if constexpr (Lift) {
        static_assert(Flip && Stream && Integer && !SeparateCorrection && !Prime && !PackedSums && MetaGroups == 32);
        // Both ranks own the same output stripe, including the same scale
        // range. Lift UE4M3 exponents only when the entire stripe fits.
        const int valid = min(T, g.n - n0) * groups;
        const auto *scales = static_cast<const half *>(g.scales) + size_t(n0) * groups;
        bool exceeds = false;
        for (int i = tid; i < valid; i += blockDim.x)
            exceeds |= float(scales[i]) > 448.f / 16.f;
        lift = __syncthreads_or(exceeds) ? 1.f : 16.f;
    }
    int prefix = *g.route >> 1;
    if constexpr (Prime) {
        static_assert(C == G && Flip && Q == 2 && SeparateCorrection && Stream);
        if constexpr (!PackedSums && Block::template stage_input_sums<Prime>) {
            // Bulk copy needs a 16-byte source; the ABI also accepts naturally
            // aligned FP32 views, handled by the regular pack_sums loads.
            if (tid == 64 && (reinterpret_cast<uintptr_t>(g.fp4_group_sums) & 15u) == 0) {
                using Raw = typename Block::template Raw<Q, Integer>;
                auto *raw = reinterpret_cast<Raw *>(&sh + 1);
                auto *sums = reinterpret_cast<typename Block::InputSums *>(raw + 1);
                Bar::init(&sums->full, 1);
                asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
                Tx::arrive_and_expect_tx(&sums->full, sizeof(sums->values));
                if constexpr (G == 1) {
                    copy_meta(g.fp4_group_sums + m0 * siglip_groups, sums->values,
                              sizeof(sums->values), &sums->full);
                } else {
#pragma unroll
                    for (int panel = 0; panel < Panels; ++panel) {
                        const int token = m0 + (panel * G + rank) * St::tokens;
                        copy_meta(g.fp4_group_sums + token * siglip_groups,
                                  sums->values + panel * sums->panel_values,
                                  sums->panel_values * sizeof(float), &sums->full);
                    }
                }
            }
        }
        if (tid == 64) prefetch_tensor_map(&maps.x);
        if (tid == 65) prefetch_tensor_map(&maps.sf);
        if (tid == 66 && (reinterpret_cast<uintptr_t>(g.out) & 15u) == 0) prefetch_tensor_map(&maps.y);
    }
    if constexpr (Q != 0) {
        using Raw = typename Block::template Raw<Q, Integer, split, SeparateCorrection && Q == siglip_batch>;
        auto *raw = reinterpret_cast<Raw *>(&sh + 1);
        if constexpr (split)
            if (tid < S) Bar::init(reinterpret_cast<uint64_t *>(raw + 1) + tid, W / 32);
        if constexpr (Prime) {
            // The plane issuer publishes its own barriers before issuing TMA.
            // Neither TMEM allocation nor another warp is on this path.
            if (tid == 128 + W) {
                const int active = unsigned(prefix - 1) < 3u ? prefix : 4;
                prefetch_tensor_map(&maps.plane[active - 1]);
                if constexpr (Block::keep_weights)
                    if (active == 1) prime_siglip_w2(*raw, maps, n0 / 8);
                if (!Block::keep_weights || active != 1) {
#pragma unroll
                    for (int slot = 0; slot < Raw::slots; ++slot) {
                        Bar::init(&raw->full[slot], 1);
                        Bar::init(&raw->free[slot], W / 32);
                    }
                    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll
                    for (int chunk = 0; chunk < (DirectFirst ? 1 : Raw::slots); ++chunk)
                        load_prefix_box(*raw, maps, active, chunk, (n0 + rank * St::weights) / 8, DirectFirst ? 1 : 0);
                }
            }
        } else if (tid < Raw::slots) {
            Bar::init(&raw->full[tid], 1);
            Bar::init(&raw->free[tid], W / 32);
        }
    }
    if constexpr (Block::keep_weights) {
        static_assert(phased && S == 4 && Q == 2 && W == 256);
        // Each decoded tile and its staged weight scales publish together.
        if (tid < siglip_groups) Bar::init(&sh.ready[tid], W / 32 + 2);
    }
    if (tid < S) {
        // Rank zero expects both CTAs' TMA bytes in one transaction arrival.
        // Each ready barrier counts every participating scale/decode warp.
        Bar::init(&sh.full[tid], 1);
        if constexpr (!Block::keep_weights)
            Bar::init(&sh.ready[tid], split ? 3 : G * (FullK ? (siglip_threads - 64) / 32 :
                      (Integer || (!Flip && !Stream) ? 2 : 1) + W / 32));
        Bar::init(&sh.retired[tid], split ? 2 : 1);
    }
    if constexpr (SeparateMetaIssuer) {
        // Warp 3 starts the metadata transfers in parallel with warp 0's
        // barrier initialization. Warp 1 allocates the accumulators below.
        if (tid == 96) {
            Bar::init(&sh.meta, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
            stage_metadata(g, sh, n0, groups, St::meta_rows);
        }
    }
    if (!tid) {
        if constexpr (!SeparateMetaIssuer) Bar::init(&sh.meta, 1);
        // A single group-2 commit multicasts one arrival to each CTA.
        Bar::init(&sh.done, 1);
        if constexpr (SeparateMetaIssuer) Bar::init(&sh.first_panel_done, 1);
        if constexpr (PackedSums) {
            static_assert(G == 1 && C == 1 && (T == 64 || T == 128) && Panels == 2 && SeparateMetaIssuer);
            // The producer supplies the 32-byte-swizzled BF16 correction
            // operand, including zeros in the seven unused group positions.
            constexpr int workers = Block::template correction_workers<Prime, SeparateMetaIssuer>;
            constexpr unsigned bytes = sizeof(sh.early.sum);
            // Both shapes copy two local 128-token panels. At M512, m0
            // selects the first or second half of the producer's sums.
            static_assert(bytes == Panels * 128 * 16 * sizeof(__nv_bfloat16));
            Bar::init(&sh.corr_ready, 1 + workers / 32);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
            Tx::arrive_and_expect_tx(&sh.corr_ready, bytes);
            const auto *src = reinterpret_cast<const __nv_bfloat16 *>(g.fp4_group_sums) + size_t(m0) * 16;
            copy_meta(src, sh.early.sum, bytes, &sh.corr_ready);
        } else {
            Bar::init(&sh.corr_ready, G * (SeparateCorrection ? Block::template correction_workers<Prime, SeparateMetaIssuer> / 32 : Stream && !FullK ? 6 : 1));
        }
        if constexpr (Prime && !SeparateMetaIssuer) {
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
            stage_metadata(g, sh, n0, groups, St::meta_rows);
        }
    }
    if constexpr (!SeparateMetaIssuer)
        if (tid < 32)
            tcgen05_alloc<cols, G>(smem(&sh.tmem));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if constexpr (SeparateCorrection && !Prime)
        if (!tid) stage_metadata(g, sh, n0, groups, St::meta_rows);
    if constexpr (!DirectFirst) synchronize<C>();
    if constexpr (SeparateMetaIssuer) {
        static_assert(G == 1 && C == 1 && Prime && !DirectFirst);
        // The issuer is the first TMEM consumer. The activation and decode
        // warps can fill stage zero while this warp allocates its accumulator.
        if (tid >= 32 && tid < 64) {
            tcgen05_alloc<cols, G>(smem(&sh.tmem));
            __syncwarp();
        }
    }
    if constexpr (phased) {
        static_assert(Prime && SeparateMetaIssuer && Integer && SeparateCorrection && C == 1);
        if (tid / 32 == 1 && warp_elect_leader()) {
            if (prefix == 1) issue_packed_siglip<false>(sh);
            else issue_packed_siglip<true>(sh);
        }
    }
    if (!phased || tid / 32 != 1) {
        switch (prefix) {
        case 1:
            if constexpr (FullK)
                full_k<1,G,T>(g, maps, sh, n0, m0, rank);
            else
                mainloop<1, Q, Stream, Integer, SeparateCorrection, C, Prime, DirectFirst, SeparateMetaIssuer, UsePhased, Lift>(g, maps, sh, n0, m0, rank, groups, lift);
            break;
        case 2:
            if constexpr (FullK)
                full_k<2,G,T>(g, maps, sh, n0, m0, rank);
            else
                mainloop<2, Q, Stream, Integer, SeparateCorrection, C, Prime, DirectFirst, SeparateMetaIssuer, UsePhased, Lift>(g, maps, sh, n0, m0, rank, groups, lift);
            break;
        case 3:
            if constexpr (FullK)
                full_k<3,G,T>(g, maps, sh, n0, m0, rank);
            else
                mainloop<3, Q, Stream, Integer, SeparateCorrection, C, Prime, DirectFirst, SeparateMetaIssuer, UsePhased, Lift>(g, maps, sh, n0, m0, rank, groups, lift);
            break;
        default:
            if constexpr (FullK)
                full_k<4,G,T>(g, maps, sh, n0, m0, rank);
            else
                mainloop<4, Q, Stream, Integer, SeparateCorrection, C, Prime, DirectFirst, SeparateMetaIssuer, UsePhased, Lift>(g, maps, sh, n0, m0, rank, groups, lift);
        }
    }
    if constexpr (SeparateMetaIssuer) {
        static_assert(G == 1 && C == 1 && Prime && (T == 64 || T == 128) && Panels == 2 && W == 256);
        static_assert(128 + W + 32 + Block::template correction_workers<Prime, SeparateMetaIssuer> == 512);
        if (!g.bias && !g.residual && (reinterpret_cast<uintptr_t>(g.out) & 15u) == 0) {
            // The eight warps containing the issuer drain panel one. The
            // other eight start on panel zero as its correction retires.
            const int panel = tid < 256 ? 1 : 0, ep = tid & 255;
            Bar::wait(panel ? &sh.done : &sh.first_panel_done, 0);
            tcgen05_fence_after_thread_sync();
            const int row = ep & 127, col = (ep / 128) * 32;
            // The last group has finished decoding. Reuse its dead raw
            // planes; the final panel's UMMA can still read the operand ring.
            using Raw = typename Block::template Raw<Q, Integer>;
            auto *raw = reinterpret_cast<Raw *>(&sh + 1);
            constexpr int boxes = T / 64;
            static_assert(alignof(Block) >= 1024 && sizeof(raw->words) == Panels * 128 * T * sizeof(__nv_bfloat16));
            auto *out = reinterpret_cast<__nv_bfloat16 (*)[128][64]>(raw->words);
#pragma unroll
            for (int box = 0; box < boxes; ++box) {
                uint32_t v[32];
                read_columns(sh.tmem + panel * T + box * 64 + col + ((ep & 96) << 16), v,
                             std::make_index_sequence<32>{});
                tcgen05_wait_ld();
#pragma unroll
                for (int h = 0; h < 32; h += 8) {
                    alignas(16) __nv_bfloat162 pairs[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        pairs[i] = __floats2bfloat162_rn(__uint_as_float(v[h + 2*i]), __uint_as_float(v[h + 2*i + 1]));
                    auto *dst = out[panel * boxes + box][row] + ((col + h) ^ ((row & 7) * 8));
                    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(pairs);
                }
                // Each box owns its raw page. Its TMA can run while the
                // same panel cohort drains the next 64 accumulator columns.
                tma_fence_async_shared();
                if (box + 1 == boxes) tcgen05_fence_before_thread_sync();
                if (panel) asm volatile("bar.sync 2,256;" ::: "memory");
                else asm volatile("bar.sync 3,256;" ::: "memory");
                if (!ep) {
                    tma_store_2d(out[panel * boxes + box], &maps.y, n0 + box * 64, m0 + panel * 128);
                    tma_commit_store_group();
                }
            }
            __syncthreads();
            if (tid / 32 == 1) tcgen05_dealloc<cols, G>(sh.tmem);
            if (!ep) tma_wait_store_group<0, true>();
            return;
        }
    }
    if ((Flip || Stream) && groups <= 32) {
        Bar::wait(&sh.done, 0);
        tcgen05_fence_after_thread_sync();
    } else {
        // Join all roles before testing parity, which can match an earlier wrap.
        __syncthreads();
        Bar::wait(&sh.retired[(groups - 1) % S], ((groups - 1) / S) & 1);
        tcgen05_fence_after_thread_sync();
        synchronize<G>();
        // The signed E0M3 terms use a different centre for each active
        // width. The long-K pass must use the same beta as the early BF16
        // correction, even when the groups span multiple TF32 tiles.
        const float center = !Integer || prefix == 1 ? 2.f :
                             prefix == 2 ? 2.125f : prefix == 3 ? 2.03125f : 2.25f;
        fixup<Lift>(g, sh, n0, m0, rank, groups, center, lift);
    }
    if constexpr (Gate) {
        static_assert(Flip && Stream && Integer && G == 2 && T == 256 && Panels == 1 && Direct);
        // Every rank has finished its shared-memory producers and its UMMA
        // stores before the epilogue borrows the retired operand ring.
        synchronize<G>();
        const uint32_t base = sh.tmem;
        auto &tile = *reinterpret_cast<emboquant::gate_up::Tile *>(sh.ring);
        static_assert(sizeof(tile) <= sizeof(sh.ring));
        emboquant::gate_up::drain(g, maps.output, tile, base, m0 + rank * 128, n0);
        tcgen05_fence_before_thread_sync();
        synchronize<G>();
        if (tid < 32) tcgen05_dealloc<cols, G>(base);
        return;
    }
    const bool bulk_store = !Direct && (g.n & 7) == 0 && (reinterpret_cast<uintptr_t>(g.out) & 15u) == 0;
    if constexpr (Block::single_output_box(Prime) && !SeparateMetaIssuer && !Direct) {
        if (bulk_store && !g.bias && !g.residual && !g.activation) {
            // Both token panels occupy consecutive 128-row pages. Drain both
            // TMEM fragments before releasing the allocation, then use one TMA.
            if (tid < 512) {
                uint32_t v[2][16];
                const int col = (tid / 128) * 16, row = tid & 127;
#pragma unroll
                for (int p = 0; p < 2; ++p)
                    read_columns(sh.tmem + p * 64 + col + ((tid & 96) << 16), v[p], std::make_index_sequence<16>{});
                tcgen05_wait_ld();
#pragma unroll
                for (int p = 0; p < 2; ++p) {
#pragma unroll
                    for (int h = 0; h < 16; h += 8) {
                        alignas(16) __nv_bfloat162 pairs[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            pairs[i] = __floats2bfloat162_rn(__uint_as_float(v[p][h + 2*i]),
                                                           __uint_as_float(v[p][h + 2*i + 1]));
                        auto *dst = sh.output_tile[p][0][row] + ((col + h) ^ ((row & 7) * 8));
                        *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(pairs);
                    }
                }
                tma_fence_async_shared();
                tcgen05_fence_before_thread_sync();
                asm volatile("bar.sync 3,512;" ::: "memory");
                if (!tid) {
                    tma_store_2d(sh.output_tile, &maps.y, n0, m0);
                    tma_commit_store_group();
                }
                if (tid / 32 == int(SeparateMetaIssuer)) tcgen05_dealloc<cols, G>(sh.tmem);
                if (!tid) tma_wait_store_group<0, true>();
            }
            return;
        }
    }
    constexpr bool wide_read = SeparateCorrection || Q == siglip_groups || (Integer && G == 1 && S == 4 && Q == 2 && MetaGroups == siglip_groups);
    static_assert(!Lift || !wide_read);
    const float inv_lift = Lift && lift == 16.f ? 1.f / 16.f : 1.f;
    const bool plain_x16 = wide_read && Flip && bulk_store && !g.bias && !g.residual && !g.activation;
    constexpr bool pipeline_store = SeparateCorrection && Panels > 1;
    constexpr bool matrix_store = Prime && G == 2 && S > 4 && Panels == 1;
    if (matrix_store && plain_x16) {
#pragma unroll
        for (int panel = 0; panel < Panels; ++panel)
            store_siglip_panel<T>(sh, panel, maps.y, n0, m0 + (panel * G + rank) * 128);
    } else if (plain_x16) {
#pragma unroll
        for (int panel = 0; panel < Panels; ++panel) {
            constexpr bool wide_panel = SeparateCorrection && T == 128 &&
                ((Prime && G == 2) || Q == siglip_batch || (Q == 0 && (Panels == 1 || G == 2)));
            constexpr int store_threads = wide_panel || Block::template stage_input_sums<Prime> ? 512 : 128 + W;
            store_plain<T, store_threads, wide_panel ? 32 : 16>(sh, panel);
            if constexpr (pipeline_store) {
                tma_fence_async_shared();
                __syncthreads();
                if (tid == 0) {
#pragma unroll
                    for (int h = 0; h < T / 64; ++h)
                        tma_store_2d(sh.output_tile[panel][h], &maps.y, n0 + h * 64,
                                     m0 + (panel * G + rank) * 128);
                    tma_commit_store_group();
                }
            }
        }
    } else {
#pragma unroll
        for (int panel = 0; panel < Panels; ++panel) {
            for (int j = tid / 128 * 8; tid < 128 + W && j < T; j += (128 + W) / 128 * 8) {
                uint32_t v[8];
                tcgen05_ld_32x32b_x8(sh.tmem + panel * T + j + ((tid & 96) << 16), v);
                tcgen05_wait_ld();
                if constexpr (Flip) {
                    const int row = m0 + panel * G * 128 + rank * 128 + tid % 128;
                    const int col = n0 + j;
                    if (row >= g.m || col >= g.n)
                        continue;
                    size_t base = size_t(row) * g.n + col;
                    auto *out = static_cast<__nv_bfloat16 *>(g.out) + base;
                    if (g.n - col >= 8 && (reinterpret_cast<uintptr_t>(out) & 15u) == 0) {
                        alignas(16) __nv_bfloat162 pairs[4];
#pragma unroll
                        for (int h = 0; h < 4; ++h) {
                            float a = __uint_as_float(v[2 * h]) * inv_lift, b = __uint_as_float(v[2 * h + 1]) * inv_lift;
                            if (g.bias) {
                                a += float(static_cast<const __nv_bfloat16 *>(g.bias)[col + 2 * h]);
                                b += float(static_cast<const __nv_bfloat16 *>(g.bias)[col + 2 * h + 1]);
                            }
                            if (g.residual) {
                                a += float(static_cast<const __nv_bfloat16 *>(g.residual)[base + 2 * h]);
                                b += float(static_cast<const __nv_bfloat16 *>(g.residual)[base + 2 * h + 1]);
                            }
                            if (g.activation) {
                                a = emboquant::unary_epilogue::apply(a, g.activation);
                                b = emboquant::unary_epilogue::apply(b, g.activation);
                            }
                            pairs[h] = __floats2bfloat162_rn(a, b);
                        }
                        if (!Direct && (g.n & 7) == 0 && (reinterpret_cast<uintptr_t>(g.out) & 15u) == 0) {
                            auto *tile = sh.output_tile[panel][j / 64][tid % 128];
                            *reinterpret_cast<uint4 *>(tile + ((j % 64) ^ ((tid & 7) * 8))) =
                                *reinterpret_cast<const uint4 *>(pairs);
                        } else
                            *reinterpret_cast<uint4 *>(out) = *reinterpret_cast<const uint4 *>(pairs);
                        continue;
                    }
                }
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    int row = Flip ? m0 + panel * G * 128 + rank * 128 + tid % 128 : m0 + panel * T + j + h;
                    int col = Flip ? n0 + j + h : n0 + tid % 128;
                    if (row < g.m && col < g.n) {
                        size_t dst = size_t(row) * g.n + col;
                        float val = __uint_as_float(v[h]) * inv_lift;
                        if (g.bias)
                            val += float(static_cast<const __nv_bfloat16 *>(g.bias)[col]);
                        if (g.residual)
                            val += float(static_cast<const __nv_bfloat16 *>(g.residual)[dst]);
                        if (g.activation)
                            val = emboquant::unary_epilogue::apply(val, g.activation);
                        if constexpr (Flip)
                            static_cast<__nv_bfloat16 *>(g.out)[dst] = __float2bfloat16_rn(val);
                        else if (Stream && !Direct && (g.n & 7) == 0 &&
                                 (reinterpret_cast<uintptr_t>(g.out) & 15u) == 0) {
                            auto *tile = sh.output_tile[0][(tid % 128) / 64][j + h];
                            tile[(tid % 64) ^ (((j + h) & 7) * 8)] = __float2bfloat16_rn(val);
                        } else
                            sh.output[j + h][tid % 128] = __float2bfloat16_rn(val);
                    }
                }
            }
        }
    }
    if constexpr (Flip || Stream) {
        if (bulk_store && !((pipeline_store || matrix_store) && plain_x16)) {
            tma_fence_async_shared();
            __syncthreads();
            if (tid == 0) {
#pragma unroll
                for (int panel = 0; panel < Panels; ++panel)
#pragma unroll
                    for (int h = 0; h < (Flip ? T / 64 : 2); ++h)
                        tma_store_2d(sh.output_tile[panel][h], &maps.y, n0 + h * 64,
                                     m0 + (Flip ? (panel * G + rank) * 128 : 0));
                tma_commit_store_group();
            }
        }
    }
    if (!Flip && (!Stream || !bulk_store)) {
        __syncthreads();
        for (int i = tid; i < T * 16; i += blockDim.x) {
            int row = i / 16, col = (i % 16) * 8;
            if (m0 + row >= g.m || n0 + col >= g.n)
                continue;
            auto *out = static_cast<__nv_bfloat16 *>(g.out) + size_t(m0 + row) * g.n + n0 + col;
            if (g.n - n0 - col >= 8 && (reinterpret_cast<uintptr_t>(out) & 15u) == 0)
                *reinterpret_cast<uint4 *>(out) = *reinterpret_cast<const uint4 *>(sh.output[row] + col);
            else
                for (int j = 0; j < min(8, g.n - n0 - col); ++j)
                    out[j] = sh.output[row][col + j];
        }
    }
    tcgen05_fence_before_thread_sync();
    synchronize<C>();
    // Rematerialize the releasing warp after the mainloop. Holding its
    // entry predicate across the entire GEMM spills one word per thread.
    uint32_t release_tid;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(release_tid));
    if (release_tid / 32 == unsigned(SeparateMetaIssuer))
        tcgen05_dealloc<cols, G>(sh.tmem);
    // The output tile is disjoint from TMEM. Its issuing thread can drain
    // the final shared-memory reads after cluster sync and deallocation.
    if constexpr ((Flip || Stream) && !Direct)
        if (!release_tid && bulk_store)
            tma_wait_store_group<0, true>();
    if constexpr (C == 2 && G == 2 && SeparateCorrection && !Prime &&
                  Q == siglip_batch && T == 128 && Panels == 2 && S == 5) {
        // Keep both ranks live until each has released the paired TMEM
        // allocation and drained its two-panel TMA source reads.
        synchronize<C>();
    }
#endif
}

template <int G, int T, int Panels = 1, int S = 3, bool Flip = false, int Q = 0, bool Stream = false, bool Direct = false, int MetaGroups = 32, bool Integer = false, bool SeparateCorrection = false, int C = G, bool Prime = false, bool DirectFirst = false, bool SeparateMetaIssuer = false, bool PackedSums = false, bool UsePhased = true, bool Lift = false, bool Gate = false>
int launch(const MsGemm &g, cudaStream_t stream, const MsProducer *output = nullptr) {
    using Block = Shared<G, T, Panels, S, Flip, MetaGroups, (Flip || Stream), PackedSums>;
    using St = typename Block::St;
    constexpr bool split = C != G;
    LaunchMaps<Q, Gate> maps{};
    if constexpr (Gate) {
        maps.output = {static_cast<uint8_t *>(output->fp4), static_cast<uint8_t *>(output->sfa),
                       output->fp4_group_sums, output->thresholds, output->forced_bits, output->route,
                       static_cast<float2 *>(output->workspace), output->min_bits, output->mode,
                       output->hadamard_block, output->crest_weight,
                       static_cast<__nv_bfloat16 *>(output->value_out)};
    }
    const uint64_t groups = (g.k + 127) / 128;
    auto encode = [](CUtensorMap &map, const void *ptr, CUtensorMapDataType type, uint64_t x, uint64_t y,
                     uint64_t pitch, uint32_t bx, uint32_t by, CUtensorMapSwizzle swizzle) {
        cuuint64_t dims[]{x, y}, strides[]{pitch};
        cuuint32_t box[]{bx, by}, steps[]{1, 1};
        return cuTensorMapEncodeTiled(&map, type, 2, const_cast<void *>(ptr), dims, strides, box, steps,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                                      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    };
    if (encode(maps.x, g.fp4, CU_TENSOR_MAP_DATA_TYPE_UINT8, groups * 64, g.m, groups * 64, 64, St::tokens,
               CU_TENSOR_MAP_SWIZZLE_64B) != CUDA_SUCCESS ||
        encode(maps.sf, g.sfa, CU_TENSOR_MAP_DATA_TYPE_UINT32, groups * 256, (g.m + 127) / 128, groups * 1024,
               256, St::atoms, CU_TENSOR_MAP_SWIZZLE_NONE) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    if constexpr (Flip || Stream) {
        const int rows = Block::single_output_box(Prime) && !SeparateMetaIssuer && !g.bias && !g.residual && !g.activation
                             ? 256 : (Flip ? 128 : T);
        if (!Direct && (g.n & 7) == 0 && (reinterpret_cast<uintptr_t>(g.out) & 15u) == 0 &&
            encode(maps.y, g.out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, g.n, g.m, g.n * 2ull, 64, rows,
                   CU_TENSOR_MAP_SWIZZLE_128B) != CUDA_SUCCESS)
            return cudaErrorInvalidValue;
    }
    if constexpr (Q != 0) {
        const uint64_t row_tiles = (g.n + 7) / 8;
        const uint64_t plane_row_tiles = (emboquant::effective_plane_rows(g.n, g.plane_rows) + 7) / 8;
        for (int p = 0; p < 4; ++p) {
            const auto *src = static_cast<const uint32_t *>(g.planes) + p * plane_row_tiles * groups * 64;
            if constexpr (Prime || (SeparateCorrection && Q == siglip_batch)) {
                // The fourth box extent contains only the P active planes.
                // Each stripe still has the same Atom32 swizzle and row pitch.
                cuuint64_t dims[]{32,groups * 2,row_tiles,uint64_t(p + 1)};
                cuuint64_t strides[]{128,groups * 256,plane_row_tiles * groups * 256};
                cuuint32_t box[]{32,2 * Q,St::weights / 8,uint32_t(p + 1)}, steps[]{1,1,1,1};
                if (cuTensorMapEncodeTiled(&maps.plane[p], CU_TENSOR_MAP_DATA_TYPE_UINT32, 4,
                        const_cast<void *>(g.planes), dims, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
                        CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
                    return cudaErrorInvalidValue;
            } else if constexpr (Stream) {
                // The innermost 128B sector is the hardware swizzle domain.
                cuuint64_t dims[] = {32, groups * 2, row_tiles}, strides[] = {128, groups * 256};
                cuuint32_t box[] = {32, Q * 2, St::weights / (split ? 16 : 8)}, steps[] = {1, 1, 1};
                if (cuTensorMapEncodeTiled(&maps.plane[p], CU_TENSOR_MAP_DATA_TYPE_UINT32, 3,
                        const_cast<uint32_t *>(src), dims, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
                        CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
                    return cudaErrorInvalidValue;
            } else if (encode(maps.plane[p], src, CU_TENSOR_MAP_DATA_TYPE_UINT32, groups * 64, row_tiles,
                       groups * 256, Q * 64, St::weights / 8, CU_TENSOR_MAP_SWIZZLE_NONE) != CUDA_SUCCESS)
                return cudaErrorInvalidValue;
        }
    }
    constexpr size_t bytes = sizeof(Block) +
        (Q == 0 ? 0 : sizeof(typename Block::template Raw<Q, Integer, split, SeparateCorrection && Q == siglip_batch>)) + (split ? S * sizeof(uint64_t) : 0) +
        (!PackedSums && Block::template stage_input_sums<Prime> ? sizeof(typename Block::InputSums) : 0);
    if constexpr (PackedSums || Block::template stage_input_sums<Prime> || (SeparateCorrection && Q == siglip_batch))
        static_assert(bytes <= 227 * 1024);
    constexpr int block_threads = Stream && Q == 0 && !SeparateCorrection ? siglip_threads :
        128 + Block::template decoder_count<Integer, SeparateCorrection && !split && Q != 2, Prime>() +
        (Stream && Q != 0 ? 32 : 0) + (SeparateCorrection ? Block::template correction_workers<Prime, SeparateMetaIssuer> : 0) +
        (split ? 32 : 0);
    // SM110a has four register-file partitions. The busiest one contains
    // ceil(warps/4) warps, each rounded up to 256 registers.
    constexpr int partition_warps = (block_threads + 127) / 128;
    constexpr int single_cta_regs = (16384 / (32 * partition_warps)) & ~7;
    constexpr int max_regs = MetaGroups == siglip_groups && SeparateCorrection
                                 ? (single_cta_regs < 128 ? single_cta_regs : 128) : 64;
    auto fn = kernel<G, T, Panels, S, Flip, Q, Stream, Direct, MetaGroups, Integer, SeparateCorrection, C, Prime, DirectFirst, (Gate ? single_cta_regs : max_regs), SeparateMetaIssuer, PackedSums, UsePhased, Lift, Gate>;
    auto rc = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (rc != cudaSuccess)
        return rc;
    // On SM110a the default carveout admits just one of these CTAs, even
    // when the second tile fits in both SMEM (1 KiB reserved/CTA) and TMEM.
    constexpr int tmem_cols = static_next_power_of_2(T * Panels + S * St::scale_cols);
    if constexpr (tmem_cols <= 256 && bytes + 1024 <= 114 * 1024) {
        rc = cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                  cudaSharedmemCarveoutMaxShared);
        if (rc != cudaSuccess)
            return rc;
    }
    constexpr int tile_n = Flip ? T : 128 * G, tile_m = (Flip ? 128 * G : T) * Panels;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {C, 1, 1};
    cudaLaunchConfig_t cfg{};
    constexpr int cluster_m = tile_m * (split ? C : 1);
    const int nc = (g.n + tile_n - 1) / tile_n, mc = (g.m + cluster_m - 1) / cluster_m;
    cfg.gridDim = Stream ? dim3(nc * C * mc) : dim3(nc * C, mc);
    cfg.blockDim = block_threads;
    cfg.dynamicSmemBytes = bytes;
    cfg.stream = stream;
    cfg.attrs = C == 2 ? &attr : nullptr;
    cfg.numAttrs = C == 2 ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, fn, maps, g);
}
} // namespace

int ms_launch_persistent_gate(const MsGemm &, const MsProducer &, cudaStream_t);

extern "C" int ms_gate_up(const MsGemm *g, const MsProducer *out, void *stream) {
    if (!g || !out || !g->fp4 || !g->sfa || !g->fp4_group_sums || !g->scales || !g->neg_sz ||
        !g->planes || !g->route || !out->fp4 || !out->sfa || !out->fp4_group_sums ||
        !out->thresholds || !out->route || !out->workspace || out->k != g->n / 2 || out->m != g->m ||
        (out->mode != 5 && out->mode != 7) || (out->hadamard_block != 0 && out->hadamard_block != 16) ||
        g->n <= 0 || g->n % 256 || g->m <= 0 ||
        g->k <= 0 || g->k > 4096 || g->residual || g->activation || g->cta_group != 2)
        return cudaErrorInvalidValue;
    using emboquant::aligned;
    if ((g->engine != 76 && g->engine != 77) || !aligned(g->planes, 16) || !aligned(g->fp4, 16) ||
        !aligned(g->sfa, 16) || !aligned(g->route, 4) || !aligned(g->fp4_group_sums, 4) ||
        !aligned(g->scales, 2) || !aligned(g->neg_sz, 2) || !aligned(g->bias, 2) ||
        !aligned(out->fp4, 8) || !aligned(out->fp4_group_sums, 4) || !aligned(out->workspace, 8) ||
        !aligned(out->route, 4) || !aligned(out->thresholds, 4) || !aligned(out->forced_bits, 4) ||
        !aligned(out->crest_weight, 4) || !aligned(out->value_out, 2))
        return cudaErrorInvalidValue;
    if (g->engine == 77) return ms_launch_persistent_gate(*g, *out, static_cast<cudaStream_t>(stream));
    return launch<2, 256, 1, 3, true, 2, true, true, 32, true, false, 2, false, false,
                  false, false, false, false, true>(*g, static_cast<cudaStream_t>(stream), out);
}

int ms_launch_register_nvfp4(const MsGemm &g, cudaStream_t stream) {
    if (!g.fp4 || !g.sfa || !g.fp4_group_sums || !g.scales || !g.neg_sz || !g.planes || !g.route || !g.out ||
        g.activation < 0 || g.activation > MS_EPILOGUE_GELU_TANH || g.activation == MS_EPILOGUE_BF16_RESIDUAL)
        return cudaErrorInvalidValue;
    if (g.engine == 71 && g.cta_group == 2) {
        // Put tokens on the UMMA M axis. Three 256-token panels share a
        // weight stripe and use 384 accumulator columns, below the TMEM limit.
        if (g.m >= 513 && g.m <= 544 && g.k == 16384 && g.n == 2048)
            return launch<2,128,3,2,true,2,true,false,32,true>(g,stream);
        if (g.m == 512 && g.k == 4304 && g.n == 1152)
            return launch<2,128,2,3,true,2,true,false,32,true>(g,stream);
        return cudaErrorNotSupported;
    }
    if (g.engine == 31 && g.m == 10) {
        if (g.cta_group != 1 || g.n % 8 || (g.k != 1024 && g.k != 2048 && g.k != 4096))
            return cudaErrorNotSupported;
        return launch<1,64,1,3,true,2,true,false,32,true>(g,stream);
    }
    if (g.engine == 31 && g.m >= 32 && g.m < 64 && g.n % 8 == 0) {
        if (g.cta_group == 2) return launch<2,128,1,3,true,2,true,false,32,true>(g,stream);
        return launch<1,64,1,3,true,2,true,false,32,true>(g,stream);
    }
    if (g.engine == 67) {
        if (g.m < 64 || g.n % 8) return cudaErrorInvalidValue;
        if (g.cta_group == 2)
            return launch<2, 128, 1, 3, true, 2, true, false, 32, true, false, 2, false, false, false, false, true, true>(g, stream);
        return launch<1, 64, 1, 3, true, 2, true, false, 32, true, false, 1, false, false, false, false, true, true>(g, stream);
    }
    if (g.engine == 63 || g.engine == 64) {
        const bool supported_m = g.m == 256 || (g.engine == 64 && g.m == 512);
        if (!supported_m || g.k != 1152 || g.n % 128 != 0 || g.cta_group != 1)
            return cudaErrorInvalidValue;
        if (g.engine == 64) {
            if ((reinterpret_cast<uintptr_t>(g.fp4_group_sums) & 15u) != 0)
                return cudaErrorInvalidValue;
            if (g.m == 512) {
                if (g.bias || g.residual || (reinterpret_cast<uintptr_t>(g.out) & 15u))
                    return launch<1, 128, 2, 4, true, 2, true, false, 9, true, true, 1, true, false, true, true, false>(g, stream);
                return launch<1, 128, 2, 4, true, 2, true, false, 9, true, true, 1, true, false, true, true>(g, stream);
            }
            return launch<1, 64, 2, 4, true, 2, true, false, 9, true, true, 1, true, false, true, true>(g, stream);
        }
        return launch<1, 64, 2, 4, true, 2, true, false, 9, true, true, 1, true, false, true>(g, stream);
    }
    if (g.engine == 54 || g.engine == 58 || g.engine == 60) {
        if (g.n % 128 != 0 || g.k != 1152 || (g.m != 256 && g.m != 512))
            return cudaErrorInvalidValue;
        if (g.cta_group == 2) {
            if (g.engine == 60) {
                if (g.m == 256)
                    return launch<2, 128, 1, 4, true, 2, true, false, 9, true, true, 2, true, true>(g, stream);
                return launch<2, 128, 2, 4, true, 2, true, false, 9, true, true, 2, true, true>(g, stream);
            }
            if (g.engine == 58) {
                // All nine decoded K groups fit for one panel. Two panels
                // leave room for six groups plus the separate raw-prefix ring.
                if (g.m == 256)
                    return launch<2, 128, 1, 9, true, 2, true, false, 9, true, true, 2, true>(g, stream);
                return launch<2, 128, 2, 6, true, 2, true, false, 9, true, true, 2, true>(g, stream);
            }
            if (g.m == 256)
                return launch<2, 128, 1, 4, true, 2, true, false, 9, true, true, 2, true>(g, stream);
            return launch<2, 128, 2, 4, true, 2, true, false, 9, true, true, 2, true>(g, stream);
        }
        if (g.cta_group != 1 || g.engine != 54) return cudaErrorInvalidValue;
        if (g.m == 256)
            return launch<1, 64, 2, 4, true, 2, true, false, 9, true, true, 1, true>(g, stream);
        return launch<1, 128, 2, 4, true, 2, true, false, 9, true, true, 1, true>(g, stream);
    }
    if (g.engine == 53) {
        if (g.k != 1152 || g.n % 128 != 0)
            return cudaErrorInvalidValue;
        if (g.m == 256 && g.cta_group == 1)
            return launch<1, 128, 1, 6, true, 0, true, false, 9, true, true>(g, stream);
        if (g.m == 512 && g.cta_group == 2)
            return launch<2, 128, 2, 6, true, 0, true, false, 9, true, true>(g, stream);
        return cudaErrorInvalidValue;
    }
    if (g.engine == 49) {
        if (g.k != 1152 || g.n % 128 != 0)
            return cudaErrorInvalidValue;
        if (g.m == 256 && g.cta_group == 1)
            return launch<1, 128, 1, 4, true, 3, true, false, 9, true, true>(g, stream);
        if (g.m == 512 && g.cta_group == 2)
            return launch<2, 128, 2, 5, true, 3, true, false, 9, true, true>(g, stream);
        return cudaErrorInvalidValue;
    }
    if (g.engine == 36 || g.engine == 38 || g.engine == 42 || g.engine == 47) {
        if (g.cta_group != 1 || (g.m != 256 && g.m != 512) || g.k != 1152 || g.n % 128 != 0)
            return cudaErrorInvalidValue;
        if (g.engine == 36) {
            if (g.m == 256)
                return launch<1, 128, 1, 4, true, 8, true, false, 9, true, true, 2>(g, stream);
            return launch<1, 128, 2, 4, true, 8, true, false, 9, true, true, 2>(g, stream);
        }
        if (g.engine == 47) {
            if (g.m == 256)
                return launch<1, 64, 2, 6, true, 0, true, false, 9, true, true>(g, stream);
            return launch<1, 128, 2, 5, true, 0, true, false, 9, true, true>(g, stream);
        }
        if (g.engine == 38) {
            if (g.m == 256)
                return launch<1, 64, 2, 4, true, 2, true, false, 9, true, true>(g, stream);
            return launch<1, 128, 2, 4, true, 2, true, false, 9, true, true>(g, stream);
        }
        if (g.m == 256)
            return launch<1, 64, 2, 4, true, 8, true, false, 9, true, true>(g, stream);
        return launch<1, 128, 2, 2, true, 8, true, false, 9, true, true>(g, stream);
    }
    if (g.engine == 25) {
        if ((g.k + 127) / 128 != siglip_groups)
            return cudaErrorInvalidValue;
        return g.cta_group == 2 ? launch<2, 128, 1, siglip_groups, true, 0, true, false, siglip_groups>(g, stream)
                                : launch<1, 64, 1, siglip_groups, true, 0, true, false, siglip_groups>(g, stream);
    }
    if (g.engine == 33) {
        if (g.m < 64 || (g.k + 127) / 128 != siglip_groups)
            return cudaErrorInvalidValue;
        if (g.cta_group == 2)
            return launch<2, 128, 1, 6, true, 9, true, false, 9, true>(g, stream);
        // Both SigLIP shapes fit one 18-CTA wave. At M=256, two panels
        // share each 64-column weight tile across all token rows.
        if (g.m > 256)
            return launch<1, 128, 2, 4, true, 2, true, false, 9, true>(g, stream);
        return launch<1, 64, 2, 4, true, 2, true, false, 9, true>(g, stream);
    }
    if (g.engine == 31 && g.m == 512 && g.k == 2048 && g.cta_group == 2) {
        if (g.n >= 16384)
            return launch<2, 192, 2, 4, true, 2, true, false, 16, true>(g, stream);
        return launch<2, 128, 2, 5, true, 2, true, false, 16, true>(g, stream);
    }
    if (g.engine == 31 && g.m == 287 && g.k == 4096 && g.cta_group == 1) {
        if (g.n <= 4096)
            return launch<1, 128, 3, 3, true, 1, true, false, 32, true>(g, stream);
        return launch<1, 128, 3, 2, true, 2, true, false, 32, true>(g, stream);
    }
    if (g.engine == 31 && g.k > 1152) {
        if (g.m < 64 || g.n % 8) return cudaErrorInvalidValue;
        // TMA bounds the final weight stripe and token tile. The producer
        // fills the final QG128 activation block, including its zero tail.
        if (g.cta_group == 2)
            return launch<2, 128, 1, 3, true, 2, true, false, 32, true>(g, stream);
        return launch<1, 64, 1, 3, true, 2, true, false, 32, true>(g, stream);
    }
    if (g.engine == 31 || g.engine == 32) {
        if (g.m < 64 || g.k > 1152)
            return cudaErrorInvalidValue;
        if (g.cta_group == 2) {
            if (g.m > 256 && g.engine == 31)
                return launch<2, 128, 2, 4, true, 3, true, false, 9, true>(g, stream);
            return launch<2, 128, 1, 4, true, 3, true, false, 9, true>(g, stream);
        }
        if (g.m > 256 && g.engine == 31)
            return launch<1, 64, 2, 3, true, 3, true, false, 9, true>(g, stream);
        return launch<1, 64, 1, 3, true, 3, true, false, 9, true>(g, stream);
    }
    if (g.engine == 19 || g.engine == 20) {
        if (g.k <= 1152 && g.m >= 64) {
            if (g.cta_group == 2) {
                if (g.engine == 20)
                    return launch<2, 128, 1, 4, true, 3, true, true, 9>(g, stream);
                if (g.m > 256)
                    return launch<2, 128, 2, 4, true, 3, true, false, 9>(g, stream);
                return launch<2, 128, 1, 4, true, 3, true, false, 9>(g, stream);
            }
            if (g.m > 256)
                return g.engine == 20 ? launch<1, 64, 2, 3, true, 3, true, true, 9>(g, stream)
                                      : launch<1, 64, 2, 3, true, 3, true, false, 9>(g, stream);
            return g.engine == 20 ? launch<1, 64, 1, 3, true, 3, true, true, 9>(g, stream)
                                  : launch<1, 64, 1, 3, true, 3, true, false, 9>(g, stream);
        }
        if (g.engine == 20)
            return cudaErrorInvalidValue;
        if (g.m < 64)
            return g.cta_group == 2 ? launch<2, 48, 1, 2, false, 3, true>(g, stream)
                                    : launch<1, 40, 1, 2, false, 3, true>(g, stream);
        if (g.m == 149)
            return g.cta_group == 2 ? launch<2, 160, 1, 2, false, 2, true>(g, stream)
                                    : launch<1, 152, 1, 2, false, 2, true>(g, stream);
        if (g.m == 287)
            return g.cta_group == 2 ? launch<2, 144, 1, 2, false, 2, true>(g, stream)
                                    : launch<1, 144, 1, 2, false, 2, true>(g, stream);
        return g.cta_group == 2 ? launch<2, 128, 2, 2, true, 2, true>(g, stream)
                                : launch<1, 128, 2, 2, true, 2, true>(g, stream);
    }
    if (g.engine == 18) {
        if (g.m == 2048 && (g.k == 768 || g.k == 3072) &&
            (g.n == 768 || g.n == 2304 || g.n == 3072)) {
            // Keep each decoded weight stripe live across two token panels.
            if (g.cta_group == 2) return launch<2, 128, 2, 3, true, 2>(g, stream);
            return launch<1, 128, 3, 2, true, 2>(g, stream);
        }
        if (g.cta_group == 2)
            return launch<2, 192, 2, 3, true, 2>(g, stream);
        if (g.m == 287)
            return launch<1, 128, 3, 2, true, 2>(g, stream);
        return launch<1, 128, 2, 3, true, 2>(g, stream);
    }
    if (g.m < 64)
        return g.cta_group == 1 ? launch<1, 40>(g, stream) : launch<2, 48, 1, 3>(g, stream);
    if (g.engine == 16)
        return g.cta_group == 1 ? launch<1, 64, 1, 3, true>(g, stream) : launch<2, 128, 1, 3, true>(g, stream);
    if (g.engine == 15) {
        if (g.cta_group == 2) {
            if (g.m > 256)
                return launch<2, 192, 2, 3, true>(g, stream);
            return launch<2, 256, 1, 3, true>(g, stream);
        }
        if (g.m == 287)
            return launch<1, 128, 3, 2, true>(g, stream);
        if (g.m >= 149)
            return launch<1, 128, 2, 3, true>(g, stream);
        return launch<1, 128, 1, 3, true>(g, stream);
    }
    if (g.cta_group == 2) {
        if (g.m <= 256)
            return launch<2, 128, 1, 3, true>(g, stream);
        return launch<2, 128, 2, 3, true>(g, stream);
    }
    if (g.m == 287)
        return launch<1, 64, 3, 2, true>(g, stream);
    return launch<1, 64, 2, 3, true>(g, stream);
}
