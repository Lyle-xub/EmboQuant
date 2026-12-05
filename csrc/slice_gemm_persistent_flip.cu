// Persistent token-major UMMA. The primary panels and any transposed tail
// share the decoded weight ring within a single traversal of K.
#include "emboquant/persistent_umma.cuh"
#include "emboquant/gate_up_epilogue.cuh"
#include "emboquant/stream_k_tail.cuh"
#include "emboquant/register_fp4.cuh"
#include <humming/utils/ptx/warp.cuh>
#include <cute/arch/copy_sm100.hpp>
#include <cstddef>

namespace {
namespace ps = emboquant::persistent;
namespace fp = emboquant::register_fp4;
using namespace emboquant::umma;
using ps::Bar;
using ps::Tx;
using ps::StreamKTail;

struct ActivationMaps {
    CUtensorMap x, sf, tail_x;
};
struct Maps : ActivationMaps {
    CUtensorMap y, sums, scale, neg, plane[4], tail_sums, wide_y;
};

struct GateMaps : Maps {
    emboquant::gate_up::Output output;
    int pairs_per_cluster, clusters_with_extra_pair;
};
struct StreamKMaps : Maps { CUtensorMap partial; };

enum class Pipeline { Tile, Panel, Pair, Split, Lookahead, Wide, Tail32, Streaming, StreamingTail, PairedStreaming, Rotated, RotatedTail, StreamKTail, K256Tail, Narrow160, CachedSfaW2, CachedSfaW4, RotatedW8, Gate, GateTail };

template <Pipeline Mode> inline constexpr bool caches_sfa =
    Mode == Pipeline::CachedSfaW2 || Mode == Pipeline::CachedSfaW4;

template <bool Enabled, int Panels> struct PanelScaleCache {};
template <int Panels> struct PanelScaleCache<true, Panels> {
    alignas(128) uint32_t panel_sfa[Panels][16][2][128];
    uint64_t sfa_ready;
};

// C is the cluster size, G the MMA group size. The split schedule exchanges
// decoded half-tiles between independent one-SM issuers in a two-CTA cluster.
template <int G, int C, int T, int Panels, int S, int Mtiles, int Q, Pipeline Mode>
struct Shared : PanelScaleCache<caches_sfa<Mode>, Panels> {
    static constexpr bool panel_ring = Mode != Pipeline::Tile, split = Mode == Pipeline::Split;
    static constexpr bool k256_tail = Mode == Pipeline::K256Tail;
    static constexpr bool stream_k = Mode == Pipeline::StreamKTail;
    static constexpr bool gate = Mode == Pipeline::Gate || Mode == Pipeline::GateTail;
    using Map = std::conditional_t<gate, GateMaps, std::conditional_t<stream_k, StreamKMaps, Maps>>;
    static constexpr bool rotated_k128 = Mode == Pipeline::Rotated || Mode == Pipeline::RotatedW8 || Mode == Pipeline::Gate;
    enum : bool { rotated = rotated_k128 || Mode == Pipeline::GateTail || Mode == Pipeline::RotatedTail || k256_tail || stream_k };
    static constexpr bool narrow_route = Mode == Pipeline::Narrow160 || caches_sfa<Mode>;
    static constexpr bool paired_streaming = Mode == Pipeline::PairedStreaming || narrow_route;
    static constexpr bool compact = paired_streaming || Mode == Pipeline::Streaming || rotated_k128;
    static constexpr bool streaming = compact || Mode == Pipeline::GateTail || Mode == Pipeline::StreamingTail || Mode == Pipeline::RotatedTail || k256_tail || stream_k;
    static constexpr int ep_warps = streaming && !stream_k && !(Mode == Pipeline::GateTail && Panels == 2) ? 8 : 4;
    static constexpr int decode_start = 4 + ep_warps;
    static constexpr bool wide = Mode == Pipeline::Wide;
    static constexpr int U = k256_tail || Mode == Pipeline::Pair || wide || paired_streaming || (Mode == Pipeline::Lookahead && T > 128) ? 2 : 1;
    static constexpr bool tail = Mode == Pipeline::GateTail || Mode == Pipeline::Tail32 || Mode == Pipeline::StreamingTail || Mode == Pipeline::RotatedTail || k256_tail || stream_k;
    enum : bool {
        overlap_input = wide || tail || compact,
        narrow_paired = paired_streaming && T == 160,
        unaligned_output = (tail && (rotated || Mode == Pipeline::StreamingTail)) || paired_streaming,
    };
    static constexpr int weights = T / G, local_weights = split ? T / 2 : weights;
    static constexpr bool paired208 = paired_streaming && T == 208;
    static constexpr int slots = stream_k ? 1 : panel_ring && !wide && !paired208 ? Panels + 1 : 2;
    // With two K256 stages and a 128x64 output page, the 208-column
    // specialization has room for one scale/beta tile and two raw tiles.
    static constexpr int metadata_slots = paired208 || stream_k || k256_tail || Mode == Pipeline::CachedSfaW4 ? 1 : 2;
    static constexpr int slot_cols = panel_ring ? T : T * Panels;
    static constexpr int weight_parts = (T + 127) / 128;
    // Successive 256-column accumulators overlap by half. Drain that
    // intersection first so the next K traversal can start after 128 columns.
    static constexpr int primary_cols = slots * slot_cols + (stream_k ? 128 : 0);
    static constexpr int sf_base = primary_cols + (tail ? 64 : 0), scale_cols = tail ? 32 : 8 * (weight_parts + Panels);
    static constexpr int scale_slots = sf_base + S * scale_cols <= 512 ? S : 1;
    static constexpr int columns = static_next_power_of_2(sf_base + scale_slots * scale_cols);
    static constexpr bool shallow_raw = tail || wide || streaming || (panel_ring && G == 1 && C == 1)
                                         || (Mode == Pipeline::Lookahead && Q == 4);
    static constexpr int raw_slots = paired_streaming && !paired208 ? 3 : shallow_raw ? 2 : 3;
    static constexpr int raw_stripes = ((local_weights / 8 * Q + 1) / 2 * 2) / Q;
    // A narrow prefix can fetch twice as many K groups in the same raw slot.
    __host__ __device__ static constexpr int fetch_groups(int planes) {
        return Mode == Pipeline::RotatedTail && planes <= 2 ? 2 * Q : Q;
    }
    // Eleven decode warps cover thirteen stripes by looping. The resulting
    // 24-warp CTA fits at 80 registers per thread.
    static constexpr int active_decoders = (paired208 || narrow_route) ? 11 : panel_ring ? (local_weights + 7) / 8 : 4;
    // The W8 route shares a launch with W2/W4/W6. Reserve their eleventh
    // decoder slot so the second scale warp keeps the same warp index.
    static constexpr int decode_warps = active_decoders + (Mode == Pipeline::RotatedW8);
    // With prepacked scales one warp covers the two 64-channel stripes.
    static constexpr int scale_warps = panel_ring && Mode != Pipeline::GateTail ? 2 : 1;
    // K256 tiles use the real 16-group scale width. The correction operand
    // keeps its 64B swizzle and only the rows owned by this MMA rank.
    static constexpr int scale_width = (U == 2 && !k256_tail) || compact ? 16 : 32;
    enum : int { tail_start = G * Panels * 128 };
    static constexpr int tail_rows = 32 / G, sum_rows = Panels * 128 + (tail ? tail_rows : 0);
    static constexpr int sum_width = wide || compact ? 16 : 32;
    static constexpr int neg_width = compact ? 16 : 32;
    static constexpr bool local_neg = U == 2 || streaming;
    static constexpr int neg_rows = tail && (streaming || T < 128) ? 128 : local_neg ? weights : T;
    // Narrow routes keep only the active plane capacity and two output pages.
    static constexpr int raw_planes = Mode == Pipeline::CachedSfaW2 ? 1 : narrow_route ? 2 : 4;
    static constexpr int pages = !narrow_route && U == 2 && (Panels == 2 || T > 128) ? 1 : 2;
    static constexpr int out_cols = streaming ? 64 : 32;
    static_assert(!streaming || pages == 2 || paired_streaming || k256_tail);
    static_assert(columns <= 512 && (C == G || (C == 2 && G == 1)));
    struct alignas(U == 2 ? 1024 : 512) PrimaryStage {
        uint8_t x[Panels][128][64*U], w[2][tail ? 128 : weights][64*U];
        using InputScales = std::conditional_t<caches_sfa<Mode>, uint32_t, uint32_t[Panels][U][2][128]>;
        InputScales sf_x;
        alignas(caches_sfa<Mode> ? 512 : alignof(uint32_t)) uint32_t sf_w[U][2][weight_parts][128];
    };
    struct alignas(alignof(PrimaryStage)) TailStage : PrimaryStage {
        uint8_t tail_x[tail_rows][64*U];
        uint32_t tail_sf_x[U][2][128], tail_sf_w[U][2][128];
    };
    using Stage = std::conditional_t<tail, TailStage, PrimaryStage>;
    union {
        Stage ring[S];
        float input_sums[Mtiles][sum_rows][sum_width];
    };
    alignas(512) __nv_bfloat16 sums[Mtiles][sum_rows][sum_width];
    // Scale and affine offset are fetched with the correction operand's
    // 64-byte swizzle. Warp 3 replaces neg with BF16 beta in that layout.
    struct alignas(512) Metadata {
        union { half scale[T][scale_width]; uint16_t scale_pair[T][scale_width]; };
        union { half neg[neg_rows][neg_width]; __nv_bfloat16 beta[neg_rows][neg_width]; };
    } meta[metadata_slots];
    alignas(512) uint32_t raw[raw_slots][raw_planes][raw_stripes][Q][64];
    alignas(streaming ? 1024 : 512) __nv_bfloat16 out[pages][128][out_cols];
    uint64_t raw_full[raw_slots], raw_free[raw_slots];
    uint64_t activated[S], decoded[S], retired[S];
    uint64_t meta_ready[2], meta_free[2], scale_ready[2], acc_ready[slots + (tail ? 2 : 0)], acc_free[slots + (tail ? 2 : 0)], sums_ready, sums_free;
    uint32_t tmem;
};

#if !defined(__CUDA_ARCH__) || defined(__CUDA_ARCH_FEAT_SM110_ALL)
template <int G> __device__ __forceinline__ void arrive_warp(uint64_t *bar) {
    __syncwarp();
    if ((threadIdx.x & 31) == 0)
        ps::cluster_arrive<G>(bar);
}

template <int G, int T> __device__ __forceinline__ void add_correction(uint32_t d, uint64_t a, uint64_t b) {
    constexpr uint32_t desc = (1u << 4) | (1u << 7) | (1u << 10) | ((T / 8) << 17) | (G << 27);
    if constexpr (G == 1)
        asm volatile("{.reg .pred p; setp.eq.u32 p,0,0; tcgen05.mma.cta_group::1.kind::f16 "
                     "[%0],%1,%2,%3,{%4,%4,%4,%4},p;}" :: "r"(d), "l"(a), "l"(b), "r"(desc), "r"(0u) : "memory");
    else
        asm volatile("{.reg .pred p; setp.eq.u32 p,0,0; tcgen05.mma.cta_group::2.kind::f16 "
                     "[%0],%1,%2,%3,{%4,%4,%4,%4,%4,%4,%4,%4},p;}" :: "r"(d), "l"(a), "l"(b), "r"(desc), "r"(0u) : "memory");
}

template <int G, int C, int T, int Panels, int S, int Mtiles, int Q, Pipeline Mode>
__device__ __forceinline__ void load_sums(const Maps &maps, Shared<G,C,T,Panels,S,Mtiles,Q,Mode> &sh, int rank) {
    // The producer exposes row-major FP32 sums. Fetch each local token panel
    // once, convert to the BF16 UMMA operand, then reuse it for all columns.
    using SM = Shared<G,C,T,Panels,S,Mtiles,Q,Mode>;
    constexpr int width = SM::sum_width;
    auto *input = reinterpret_cast<float *>(sh.input_sums);
    if constexpr (SM::overlap_input) {
        // Only the last operand stage is borrowed during startup. The
        // epilogue warps can convert sums while the producers fill stage 0.
        static_assert(sizeof(sh.input_sums) <= sizeof(sh.ring[0]));
        if (threadIdx.x < 128 || threadIdx.x >= 256) return;
        input = reinterpret_cast<float *>(&sh.ring[S-1]);
    }
    const int worker = threadIdx.x - (SM::overlap_input ? 128 : 0);
    if (worker == (SM::overlap_input ? 0 : 32)) {
        Tx::arrive_and_expect_tx(&sh.sums_ready, sizeof(sh.input_sums));
#pragma unroll
        for (int m = 0; m < Mtiles; ++m)
#pragma unroll
            for (int p = 0; p < Panels; ++p)
                tma_load_2d(&maps.sums, input + (m * SM::sum_rows + p * 128) * width, &sh.sums_ready, 0,
                            ((m * Panels + p) * C + rank) * 128);
        if constexpr (SM::tail)
            tma_load_2d(&maps.tail_sums, input + Panels * 128 * width, &sh.sums_ready, 0, SM::tail_start + rank * SM::tail_rows);
    }
    Bar::wait(&sh.sums_ready, 0);
    for (int i = worker; i < Mtiles * SM::sum_rows * width / 4; i += (SM::overlap_input ? 128 : blockDim.x)) {
        int row = i / (width / 4), j = (i % (width / 4)) * 4;
        auto v = reinterpret_cast<const float4 *>(input)[i];
        auto a = __floats2bfloat162_rn(v.x,v.y), b = __floats2bfloat162_rn(v.z,v.w);
        const int swizzle = width == 16 ? (row & 4) * 2 : (row & 6) * 4;
        auto *dst = reinterpret_cast<__nv_bfloat16 *>(sh.sums) + row * width + (j ^ swizzle);
        *reinterpret_cast<uint2 *>(dst) = make_uint2(*reinterpret_cast<const uint32_t *>(&a), *reinterpret_cast<const uint32_t *>(&b));
    }
    tma_fence_async_shared();
    if constexpr (SM::overlap_input)
        arrive_warp<1>(&sh.sums_free);
    else
        synchronize<C>();
}

template <int Width>
__device__ __forceinline__ uint64_t sum_operand(const __nv_bfloat16 *p) {
    if constexpr (Width == 32)
        return tcgen05_smem_desc<64>(p);
    else {
        static_assert(Width == 16);
        // K-major B32, eight rows per core matrix and a 16-byte lead.
        return (uint64_t(smem(p) >> 4) & 0x3fff) | (1ull << 16) | (16ull << 32) | (1ull << 46) | (6ull << 61);
    }
}

__device__ __forceinline__ void load32(uint32_t address, uint32_t (&v)[32]) {
    cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b32x::copy(
        address,
        v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],v[8],v[9],v[10],v[11],v[12],v[13],v[14],v[15],
        v[16],v[17],v[18],v[19],v[20],v[21],v[22],v[23],v[24],v[25],v[26],v[27],v[28],v[29],v[30],v[31]);
}

template <int G, class SM>
__device__ __forceinline__ void plain_stripe(SM &sh, int offset, int ep, int page, int slot, bool release) {
    uint32_t v[32];
    load32(sh.tmem + offset + ((ep & 96) << 16), v);
    tcgen05_wait_ld();
    if (release) {
        tcgen05_fence_before_thread_sync();
        arrive_warp<G>(&sh.acc_free[slot]);
    }
#pragma unroll
    for (int k = 0; k < 32; k += 8) {
        alignas(16) __nv_bfloat162 pairs[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            pairs[i] = __floats2bfloat162_rn(__uint_as_float(v[k + i * 2]), __uint_as_float(v[k + i * 2 + 1]));
        *reinterpret_cast<uint4 *>(sh.out[page][ep] + (k ^ ((ep & 6) * 4))) = *reinterpret_cast<const uint4 *>(pairs);
    }
}

// The C ABI permits naturally aligned BF16 output views.
__device__ __forceinline__ void store_eight(__nv_bfloat16 *dst, uint4 packed) {
    if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0) {
        *reinterpret_cast<uint4 *>(dst) = packed;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i)
            dst[i] = reinterpret_cast<const __nv_bfloat16 *>(&packed)[i];
    }
}

// Four epilogue warps fill a 128x64 TMA page. Only the middle 128 TMEM
// columns are immediately reused. The two outer halves alternate each job.
template <int G, class SM>
__device__ __forceinline__ void drain_stream_k_page(const MsGemm &g, const StreamKMaps &maps,
                                                    SM &sh, int n0, int rank, int seq,
                                                    int part, int &store_iter) {
    const int ep = threadIdx.x - 128, base_row = rank * 128;
    const bool partial = part >= 0;
    const auto *map = partial ? &maps.partial : &maps.wide_y;
    Bar::wait(&sh.acc_ready[0], seq & 1);
    tcgen05_fence_after_thread_sync();
#pragma unroll 1
    for (int step = 0; step < 256; step += 64) {
        const int col = step ^ ((seq & 1) ? 0 : 128), page = store_iter & 1;
        if (ep == 0 && store_iter >= 2) tma_wait_store_group<1,true>();
        asm volatile("bar.sync 1,128;" ::: "memory");
#pragma unroll
        for (int h = 0; h < 64; h += 32) {
            uint32_t v[32];
            load32(sh.tmem + (seq & 1) * 128 + col + h + ((ep & 96) << 16), v);
            tcgen05_wait_ld();
            if (step == 64 && h == 32) {
                tcgen05_fence_before_thread_sync();
                arrive_warp<G>(&sh.acc_free[0]);
            }
#pragma unroll
            for (int k = 0; k < 32; k += 8) {
                alignas(16) __nv_bfloat162 pairs[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    pairs[i] = __floats2bfloat162_rn(__uint_as_float(v[k+2*i]), __uint_as_float(v[k+2*i+1]));
                auto *dst = sh.out[page][ep] + ((h+k) ^ ((ep & 7)*8));
                *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(pairs);
            }
        }
        tma_fence_async_shared();
        asm volatile("bar.sync 1,128;" ::: "memory");
        if (ep == 0) {
            tma_store_2d(sh.out[page], map, (partial ? 0 : n0) + col,
                         base_row + (partial ? part * StreamKTail::rows : 0));
            tma_commit_store_group();
        }
        ++store_iter;
    }
}

template <int G, int C, int T, int Panels, int S, int Mtiles, int Q, Pipeline Mode>
__device__ __forceinline__ void drain(const MsGemm &g, const typename Shared<G,C,T,Panels,S,Mtiles,Q,Mode>::Map &maps, Shared<G,C,T,Panels,S,Mtiles,Q,Mode> &sh,
                                      int n0, int m, int rank, int seq, int &store_iter) {
    using SM = Shared<G,C,T,Panels,S,Mtiles,Q,Mode>;
    const int ep = threadIdx.x - 128;
    const bool tma = !SM::stream_k;
#pragma unroll
    for (int p = 0; p < Panels; ++p) {
        const int ticket = SM::panel_ring ? seq * Panels + p : seq;
        const int slot = ticket % SM::slots;
        if (SM::panel_ring || p == 0) {
            Bar::wait(&sh.acc_ready[slot], (ticket / SM::slots) & 1);
            tcgen05_fence_after_thread_sync();
        }
        const int offset = slot * SM::slot_cols + (SM::panel_ring ? 0 : p * T) + (SM::stream_k ? (seq & 1) * 128 : 0);
        const int base_row = ((m * Panels + p) * C + rank) * 128, row = base_row + ep;
        for (int j = 0; j < T; j += 32) {
            int page = store_iter % SM::pages;
            if (tma && ep == 0 && store_iter >= SM::pages)
                tma_wait_store_group<SM::pages-1,true>();
            asm volatile("bar.sync 1,128;" ::: "memory");
            if (tma && SM::panel_ring && !g.bias && !g.residual && j + 32 <= T) {
                plain_stripe<G>(sh, offset + j, ep, page, slot, j + 32 == T);
            } else
#pragma unroll
            for (int k = 0; k < 32 && j + k < T; k += 8) {
                uint32_t v[8];
                tcgen05_ld_32x32b_x8(sh.tmem + offset + j + k + ((ep & 96) << 16), v);
                tcgen05_wait_ld();
                if ((SM::panel_ring || p == Panels - 1) && j + k == T - 8) {
                    tcgen05_fence_before_thread_sync();
                    arrive_warp<G>(&sh.acc_free[slot]);
                }
                const int col = n0 + j + k;
                uint4 packed;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float a = __uint_as_float(v[2*h]), b = __uint_as_float(v[2*h+1]);
                    if (col + 2*h < g.n) {
                        if (g.bias) {
                            const auto *bias = static_cast<const __nv_bfloat16 *>(g.bias) + col + 2*h;
                            a += float(bias[0]); b += float(bias[1]);
                        }
                        if (g.residual && row < g.m) {
                            const auto *r = static_cast<const __nv_bfloat16 *>(g.residual) + size_t(row)*g.n + col + 2*h;
                            a += float(r[0]); b += float(r[1]);
                        }
                    }
                    auto bf = __floats2bfloat162_rn(a,b);
                    reinterpret_cast<uint32_t *>(&packed)[h] = *reinterpret_cast<const uint32_t *>(&bf);
                }
                if (!tma || (T % 32 && j + 32 > T)) {
                    if (row < g.m && col < g.n)
                        store_eight(static_cast<__nv_bfloat16 *>(g.out) + size_t(row) * g.n + col, packed);
                } else
                    *reinterpret_cast<uint4 *>(sh.out[page][ep] + (k ^ ((ep & 6) * 4))) = packed;
            }
            if (!tma || (T % 32 && j + 32 > T)) continue;
            ++store_iter;
            tma_fence_async_shared();
            asm volatile("bar.sync 1,128;" ::: "memory");
            if (ep == 0) {
                tma_store_2d(sh.out[page], &maps.y, n0 + j, base_row);
                tma_commit_store_group();
            }
        }
    }
}

// Two 128-thread cohorts read adjacent 32-column TMEM stripes. A full
// page covers 128x64 BF16 values. The last 32 columns use a packed B64
// page and a 16-column tail writes coalesced BF16 vectors directly.
template <bool Add, int G, int C, int T, int Panels, bool Plain = false, class SM>
__device__ __forceinline__ void drain_streaming(const MsGemm &g, const Maps &maps, SM &sh,
                                               int n0, int m, int rank, int seq, int &store_iter) {
    const bool tma = Plain || !SM::unaligned_output || !(reinterpret_cast<uintptr_t>(g.out) & 15u);
    const int worker = threadIdx.x - 128, ep = worker & 127, half = (worker / 128) * 32;
#pragma unroll
    for (int p = 0; p < Panels; ++p) {
        const int ticket = seq * Panels + p, slot = ticket % SM::slots;
        Bar::wait(&sh.acc_ready[slot], (ticket / SM::slots) & 1);
        tcgen05_fence_after_thread_sync();
        const int base_row = ((m * Panels + p) * C + rank) * 128, row = base_row + ep;
#pragma unroll
        for (int j = 0; j < T; j += 64) {
            const int width = min(64, T-j), active = min(32, width - half), page = store_iter % SM::pages;
            if (tma && width >= 32) {
                if (worker == 0 && store_iter >= SM::pages) tma_wait_store_group<SM::pages-1,true>();
                asm volatile("bar.sync 1,256;" ::: "memory");
            }
            // With two primary panels and a prompt tail, the four-route
            // specialization needs two 16-value drains to avoid local spills.
            constexpr int fragment = SM::k256_tail || (SM::tail && Panels == 2) ? 16 : 32;
#pragma unroll
            for (int start = 0; start < 32; start += fragment) {
                uint32_t v[fragment];
                if (start < active) {
                    const uint32_t src = sh.tmem + slot*T + j + half + start + ((ep & 96) << 16);
                    if constexpr (fragment == 32) {
                        if (active == 32) load32(src, v);
                        else
                            cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b16x::copy(src,
                                v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],v[8],v[9],v[10],v[11],v[12],v[13],v[14],v[15]);
                    } else {
                        cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b16x::copy(src,
                            v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],v[8],v[9],v[10],v[11],v[12],v[13],v[14],v[15]);
                    }
                    tcgen05_wait_ld();
                }
                if (j + 64 >= T && start + fragment == 32) {
                    tcgen05_fence_before_thread_sync();
                    arrive_warp<G>(&sh.acc_free[slot]);
                }
#pragma unroll
                for (int k = 0; k < fragment; k += 8) {
                    if (k + start >= active) continue;
                    const int col = n0+j+half+start+k;
                    alignas(16) __nv_bfloat162 pairs[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float a = __uint_as_float(v[k+2*i]), b = __uint_as_float(v[k+2*i+1]);
                        if constexpr (Add) if (col < g.n) {
                            if (g.bias) {
                                const auto *v_bias = static_cast<const __nv_bfloat16 *>(g.bias) + col + 2*i;
                                a += float(v_bias[0]); b += float(v_bias[1]);
                            }
                            if (g.residual && row < g.m) {
                                const auto *r = static_cast<const __nv_bfloat16 *>(g.residual) + size_t(row)*g.n + col + 2*i;
                                a += float(r[0]); b += float(r[1]);
                            }
                        }
                        pairs[i] = __floats2bfloat162_rn(a,b);
                    }
                    const uint4 packed = *reinterpret_cast<const uint4 *>(pairs);
                    if (tma && width >= 32) {
                        const int swizzle = width == 64 ? (ep & 7)*8 : (ep & 6)*4;
                        auto *dst = reinterpret_cast<__nv_bfloat16 *>(sh.out[page]) + ep*width + ((half+start+k) ^ swizzle);
                        *reinterpret_cast<uint4 *>(dst) = packed;
                    } else if (col < g.n && row < g.m) {
                        store_eight(static_cast<__nv_bfloat16 *>(g.out) + size_t(row)*g.n + col, packed);
                    }
                }
            }
            if (tma && width >= 32) {
                tma_fence_async_shared();
                asm volatile("bar.sync 1,256;" ::: "memory");
                if (worker == 0) {
                    tma_store_2d(sh.out[page], width == 64 ? &maps.wide_y : &maps.y, n0+j, base_row);
                    tma_commit_store_group();
                }
                ++store_iter;
            }
        }
    }
}

// Main accumulator columns map to weights. The 32-column tail accumulator
// maps its columns to tokens, so a warp directly stores adjacent channels.
template <int G, class SM>
__device__ __forceinline__ void drain_tail(const MsGemm &g, SM &sh, int n0, int rank, int seq, int part = -1) {
    const int ep = threadIdx.x - 128, n = n0 + rank * SM::weights + ep;
    const int slot = seq & 1;
    Bar::wait(&sh.acc_ready[SM::slots + slot], (seq / 2) & 1);
    tcgen05_fence_after_thread_sync();
    for (int j = 0; j < 32; j += 8) {
        uint32_t v[8];
        tcgen05_ld_32x32b_x8(sh.tmem + SM::primary_cols + slot * 32 + j + ((ep & 96) << 16), v);
        tcgen05_wait_ld();
        if (j == 24) {
            tcgen05_fence_before_thread_sync();
            arrive_warp<G>(&sh.acc_free[SM::slots + slot]);
        }
        if constexpr (SM::rotated) {
            const bool partial = SM::stream_k && part >= 0;
            if (!partial && (g.bias || g.residual) && ep < SM::weights && n < g.n) {
                const float bias = g.bias ? float(static_cast<const __nv_bfloat16 *>(g.bias)[n]) : 0.f;
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    const int row = SM::tail_start + j + h;
                    float a = __uint_as_float(v[h]) + bias;
                    if (g.residual && row < g.m)
                        a += float(static_cast<const __nv_bfloat16 *>(g.residual)[size_t(row) * g.n + n]);
                    v[h] = __float_as_uint(a);
                }
            }
            // Exchange the low token/channel bits inside each eight-lane
            // group to issue one 16-byte store for its eight output values.
            auto packed = ps::transpose_bf16(v, ep);
            const int row = SM::tail_start + j + (ep & 7), local = rank * SM::weights + (ep & ~7);
            if ((ep & ~7) < SM::weights && n0 + local < g.n && row < g.m) {
                if (partial)
                    *reinterpret_cast<uint4 *>(static_cast<__nv_bfloat16 *>(g.workspace)
                        + part * StreamKTail::tile_elements + row * StreamKTail::cols + local) = packed;
                else
                    store_eight(static_cast<__nv_bfloat16 *>(g.out) + size_t(row) * g.n + n0 + local, packed);
            }
        } else if (ep < SM::weights && n < g.n) {
            float bias = g.bias ? float(static_cast<const __nv_bfloat16 *>(g.bias)[n]) : 0.f;
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const int m = SM::tail_start + j + h;
                if (m < g.m) {
                    const size_t idx = size_t(m) * g.n + n;
                    float a = __uint_as_float(v[h]) + bias;
                    if (g.residual) a += float(static_cast<const __nv_bfloat16 *>(g.residual)[idx]);
                    static_cast<__nv_bfloat16 *>(g.out)[idx] = __float2bfloat16_rn(a);
                }
            }
        }
    }
}

// A decode warp owns one eight-channel stripe and preloads its Q groups.
// Keep the raw slot until every register value has fed a published operand
// store. A lane-0 arrival alone does not consume other lanes' pending loads.
template <int P, bool Integer, int G, int S, int Q, class SM>
__device__ __forceinline__ void decode_chunks(SM &sh, int groups, int &iter) {
    static_assert((SM::U == 1 || Q == SM::U) && !SM::split && SM::active_decoders * 8 == SM::weights);
    const int tid = threadIdx.x, tile = tid / 32 - SM::decode_start, lane = tid & 31;
    const int word = (lane >> 3) * 16 + (lane & 3) * 2 + ((lane >> 2) & 1);
    for (int kg = 0; kg < groups; kg += Q, iter += Q / SM::U) {
        const int chunk = iter * SM::U / Q, raw = chunk % SM::raw_slots;
        Bar::wait(&sh.raw_full[raw], (chunk / SM::raw_slots) & 1);
        uint32_t first[Q][P], second[Q][P];
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            const int sector = 2 * (tile * Q + q) + (lane >> 4);
            const int ic = word ^ ((sector & 3) * 8);
#pragma unroll
            for (int p = 0; p < P; ++p) {
                const auto *src = reinterpret_cast<const uint32_t *>(sh.raw[raw]) +
                                  ((p * SM::raw_stripes + tile) * Q + q) * 64;
                asm volatile("ld.shared.b32 %0, [%1];" : "=r"(first[q][p]) : "r"(smem(src+ic)) : "memory");
                asm volatile("ld.shared.b32 %0, [%1];" : "=r"(second[q][p]) : "r"(smem(src+(ic ^ 8))) : "memory");
            }
        }
        if constexpr (SM::U == 2) {
            fp::PackedTerms packed[2];
#pragma unroll
            for (int q = 0; q < 2; ++q)
                packed[q] = fp::pack_terms<P,true,true,Integer>(first[q],second[q],{});
            const int slot = iter % S;
            if (iter == S - 1) Bar::wait(&sh.sums_free, 0);
            if (iter >= S) Bar::wait(&sh.retired[slot], ((iter / S) - 1) & 1);
            const int row = tile * 8 + (lane & 3) * 2 + ((lane >> 2) & 1);
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int byte = (q * 64 + (lane >> 3) * 16) ^ ((row & 7) * 16);
                *reinterpret_cast<uint4 *>(sh.ring[slot].w[0][row] + byte) = packed[q].hi;
                if constexpr (P > 1)
                    *reinterpret_cast<uint4 *>(sh.ring[slot].w[1][row] + byte) = packed[q].lo;
            }
            tma_fence_async_shared();
            arrive_warp<G>(&sh.decoded[slot]);
        } else {
#pragma unroll
            for (int q = 0; q < Q; ++q) {
                const int k = iter + q, slot = k % S;
                auto v = fp::pack_terms<P,true,true,Integer>(first[q], second[q], {});
                if (k == S - 1) Bar::wait(&sh.sums_free, 0);
                if (k >= S) Bar::wait(&sh.retired[slot], ((k / S) - 1) & 1);
                fp::store_packed<P>(sh.ring[slot], tile, v);
                tma_fence_async_shared();
                arrive_warp<G>(&sh.decoded[slot]);
            }
        }
        arrive_warp<1>(&sh.raw_free[raw]);
    }
}

#include "emboquant/persistent_gate_epilogue.cuh"

struct GateJobs {
    int first, count;
};

__device__ __forceinline__ GateJobs gate_jobs(const GateMaps &maps, int cluster) {
    const int pairs = maps.pairs_per_cluster, extra = maps.clusters_with_extra_pair;
    return {2 * (cluster * pairs + min(cluster, extra)), 2 * (pairs + (cluster < extra))};
}

// The eight output warps advance only TMEM tickets. Keeping them out of the
// P-specific K loop also keeps the raw-plane iterators out of their registers.
template <int Panels, class SM>
__device__ __forceinline__ void gate_epilogue_jobs(const MsGemm &g, const GateMaps &maps, SM &sh) {
    const GateJobs jobs = gate_jobs(maps, blockIdx.x / 2);
    for (int seq = 0; seq < jobs.count; ++seq)
        drain_gate<Panels>(g, maps.output, sh, (jobs.first + seq) * 128, blockIdx.x % 2, seq);
}


template <int P, bool Integer, bool Plain = false, int FixedJobs = 0, int G, int C, int T, int Panels, int S, int Mtiles, int Q, Pipeline Mode>
__device__ void work(const MsGemm &g, const typename Shared<G,C,T,Panels,S,Mtiles,Q,Mode>::Map &maps, const ActivationMaps &activation, Shared<G,C,T,Panels,S,Mtiles,Q,Mode> &sh) {
    using SM = Shared<G,C,T,Panels,S,Mtiles,Q,Mode>;
    constexpr int U = SM::U;
    constexpr bool multicast = C != G && !SM::split;
    constexpr bool prepared_scales = (SM::tail && SM::rotated && !SM::stream_k) || (SM::narrow_paired && P <= 2);
    constexpr int weights = SM::weights, terms = P == 1 ? 1 : 2, fetch_q = SM::fetch_groups(P);
    static_assert(fetch_q * P <= Q * SM::raw_planes);
    const int tid = threadIdx.x, rank = blockIdx.x % C, role = tid / 32;
    if constexpr (Mode == Pipeline::RotatedW8) {
        static_assert(Plain && P == 4 && T == 160 && S == 3 && Q == 4 && SM::active_decoders == 10);
        if (role == SM::decode_start + SM::active_decoders) return;
    }
    // The aligned M512 W4 worker retains the generic epilogue. Its
    // validated N=6144 gives 39 T160 tiles; keeping that bound immediate
    // avoids a local-memory spill across the persistent tile loop.
    static_assert(!FixedJobs || (FixedJobs == (6144 + T - 1) / T && P == 2 && !Plain && Mode == Pipeline::Narrow160));
    const int jobs = FixedJobs ? FixedJobs : SM::stream_k ? StreamKTail::full_tiles + StreamKTail::compact_parts :
                     (g.n + T - 1) / T;
    // The single-panel 256+32 schedule is LLaMA K4096. π0.5 has
    // two 256-row panels followed by at most 32 prompt tokens at K2048.
    const int groups = SM::rotated ? (SM::tail && Panels == 1 ? 32 : 16) : g.k / 128;
    const int k_start = SM::rotated ? ((blockIdx.x / C) % (groups / fetch_q)) * fetch_q : 0;
    const bool is_scale = role == 3 || (SM::scale_warps == 2 && role == SM::decode_start + SM::decode_warps);
    const int scale_lane = (role == 3 ? 0 : 32) + (tid & 31);
    const int weight_rank = G == 2 ? rank : 0;
    const bool leader = warp_elect_leader();
    int sequence = 0, iter = 0, store_iter = 0, local_job = 0;
    const int workers = gridDim.x / C, cluster = blockIdx.x / C;
    GateJobs pairs{};
    if constexpr (SM::gate) {
        static_assert(Mtiles == 1);
        pairs = gate_jobs(maps, cluster);
    }
    const int first_job = SM::gate ? 0 : cluster;
    const int stride = SM::gate ? 1 : workers;
    const int end_job = SM::gate ? pairs.count : jobs;
    // Both halves of a QG128 gate group stay adjacent on the same worker.
    for (int job = first_job; job < end_job; job += stride, local_job += !SM::gate) {
        const int nc_local = SM::gate ? job : local_job;
        StreamKTail::Job tile{SM::gate ? pairs.first + job : job, 0, groups, -1};
        if constexpr (SM::stream_k) tile = StreamKTail::job<true>(job);
        const int count = tile.end - tile.first;
        const int n0 = tile.col * T, mb = nc_local % SM::metadata_slots;
        auto &meta = sh.meta[mb];
        if (role == 0 && leader) {
            if (nc_local >= SM::metadata_slots)
                Bar::wait(&sh.meta_free[mb], ((nc_local / SM::metadata_slots) - 1) & 1);
            Tx::arrive_and_expect_tx(&sh.meta_ready[mb], sizeof(meta.scale) + (tile.end == groups ? sizeof(meta.neg) : 0));
            tma_load_2d(&maps.scale, meta.scale, &sh.meta_ready[mb], 0, n0);
            if (tile.end == groups)
                tma_load_2d(&maps.neg, meta.neg, &sh.meta_ready[mb], 0, n0 + (SM::local_neg ? weight_rank * weights : 0));
        }
        if constexpr (caches_sfa<Mode>) {
            // Both ranks publish their local SFA arrivals through decoded[0].
            if (is_scale && nc_local == 0) Bar::wait(&sh.sfa_ready, 0);
        }
        if (is_scale)
            Bar::wait(&sh.meta_ready[mb], (nc_local / SM::metadata_slots) & 1);
        constexpr float center = !Integer || P == 1 ? 2.f : P == 2 ? 2.125f : P == 3 ? 2.03125f : 2.25f;
        if constexpr (prepared_scales) {
            if (role >= SM::decode_start && !is_scale) {
                Bar::wait(&sh.meta_ready[mb], (nc_local / SM::metadata_slots) & 1);
#pragma unroll
                for (int half = 0; half < G; ++half) {
#pragma unroll
                    for (int i = 0; i < 8; i += 32 / SM::scale_width) {
                        const int lane = tid & 31;
                        const int r = (role - SM::decode_start) * 8 + i + lane / SM::scale_width;
                        if constexpr (SM::narrow_route) {
                            if (r >= weights) continue;
                        }
                        const int row = half * weights + r, j = lane % SM::scale_width;
                        const int beta_col = SM::scale_width == 16 ? j ^ ((r & 4) * 2) : j;
                        const float scale = float(meta.scale[row][j]);
                        if (half == rank)
                            meta.beta[r][beta_col] = __float2bfloat16_rn(fmaf(center, scale, float(meta.neg[r][beta_col])));
                        constexpr float high = P == 1 ? 1.f : .5f;
                        constexpr float low = P == 2 ? .25f : P == 4 ? fp::w8_low_scale : .0625f;
                        uint16_t code;
                        if constexpr (P == 1) code = __nv_fp8_e4m3(scale).__x;
                        else code = __nv_fp8x2_e4m3(make_float2(scale * high, scale * low)).__x;
                        meta.scale_pair[row][j] = code;
                    }
                }
                arrive_warp<1>(&sh.scale_ready[mb]);
            }
            if (is_scale) Bar::wait(&sh.scale_ready[mb], (nc_local / SM::metadata_slots) & 1);
        } else if constexpr (SM::tail && SM::rotated) {
            if (role >= SM::decode_start && !is_scale && tile.end == groups) {
                Bar::wait(&sh.meta_ready[mb], (nc_local / SM::metadata_slots) & 1);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = (role - SM::decode_start) * 8 + i;
                    const int j = tid & 31;
                    meta.beta[r][j] = __float2bfloat16_rn(fmaf(center, float(meta.scale[rank * weights + r][j]),
                                                               float(meta.neg[r][j])));
                }
            }
        }
#pragma unroll 1
        for (int m = 0; m < Mtiles; ++m, sequence += !SM::gate) {
            const int seq = SM::gate ? job : sequence;
            if (role >= 4 && role < SM::decode_start) {
                if constexpr (SM::gate) continue;
                if constexpr (SM::stream_k) {
                    if (tile.part >= 0 || (!g.bias && !g.residual && !(reinterpret_cast<uintptr_t>(g.out) & 15u)))
                        drain_stream_k_page<G>(g,maps,sh,n0,rank,seq,tile.part,store_iter);
                    else
                        drain(g,maps,sh,n0,m,rank,seq,store_iter);
                } else if constexpr (SM::streaming) {
                    if constexpr (Plain)
                        drain_streaming<false,G,C,T,Panels,true>(g,maps,sh,n0,m,rank,seq,store_iter);
                    else if (g.bias || g.residual)
                        drain_streaming<true,G,C,T,Panels>(g,maps,sh,n0,m,rank,seq,store_iter);
                    else
                        drain_streaming<false,G,C,T,Panels>(g,maps,sh,n0,m,rank,seq,store_iter);
                } else
                    drain(g,maps,sh,n0,m,rank,seq,store_iter);
                if constexpr (SM::tail)
                    if (tid < 256) drain_tail<G>(g,sh,n0,rank,seq,tile.part);
                continue;
            }
            if constexpr (SM::rotated) {
                if (role >= SM::decode_start && !is_scale) {
                    decode_chunks<P,Integer,G,S,fetch_q>(sh,count,iter);
                    continue;
                }
            }
            for (int kg = 0; kg < count; kg += U, ++iter) {
                // Both MMA ranks follow the same permutation. Tickets, K=0
                // accumulation, and the final affine correction stay logical.
                const int physical_kg = SM::stream_k && tile.part >= 0 ? tile.first + kg
                                       : SM::rotated ? ((kg + k_start) & (groups - 1)) : kg;
                int s = iter % S, phase = (iter / S) & 1;
                auto &st = sh.ring[s];
                if constexpr (SM::overlap_input) {
                    if (iter == S - 1 && (role == 1 || is_scale || role >= SM::decode_start))
                        Bar::wait(&sh.sums_free, 0);
                }
                if (role == 0 && leader) {
#pragma unroll
                    for (int u = 0; u < U; ++u) {
                        if ((kg + u) % fetch_q) continue;
                        const int chunk = (iter * U + u) / fetch_q, raw = chunk % SM::raw_slots;
                        if (chunk >= SM::raw_slots)
                            Bar::wait(&sh.raw_free[raw], ((chunk / SM::raw_slots) & 1) ^ 1);
                        Tx::arrive_and_expect_tx(&sh.raw_full[raw], P * SM::local_weights * 32 * fetch_q);
                        if (!multicast || rank == 0) {
                            const int start = SM::split ? rank * SM::local_weights : weight_rank * weights;
                            if constexpr (SM::wide || SM::tail || SM::streaming) {
                                // A single transaction spans exactly the active plane prefix.
                                tma_load_4d<1,SM::streaming>(&maps.plane[P-1], sh.raw[raw], &sh.raw_full[raw],
                                            0, (physical_kg + u) * 2, (n0 + start) / 8, 0);
                            } else {
#pragma unroll
                                for (int plane = 0; plane < P; ++plane)
                                    tma_load_3d<multicast ? 2 : 1>(&maps.plane[plane], sh.raw[raw][plane],
                                        &sh.raw_full[raw], 0, (physical_kg + u) * 2, (n0 + start) / 8);
                            }
                        }
                    }
                } else if (role == 1 && leader) {
                    if (iter >= S)
                        Bar::wait(&sh.retired[s], phase ^ 1);
                    int bytes = sizeof(st.x) + (caches_sfa<Mode> ? 0 : sizeof(st.sf_x));
                    if constexpr (SM::tail) bytes += sizeof(st.tail_x) + sizeof(st.tail_sf_x);
                    if (G == 1 || rank == 0)
                        Tx::arrive_and_expect_tx(&sh.activated[s], G * bytes);
#pragma unroll
                    for (int p = 0; p < Panels; ++p) {
                        int r = (m * Panels + p) * C + rank;
                        tma_load_2d<1,false,G>(&activation.x, st.x[p], &sh.activated[s], physical_kg * 64, r * 128);
                        if constexpr (!caches_sfa<Mode>) {
                            if constexpr (U == 2)
                                tma_load_3d<1,false,G>(&activation.sf, st.sf_x[p], &sh.activated[s], 0, physical_kg, r);
                            else
                                tma_load_2d<1,false,G>(&activation.sf, st.sf_x[p], &sh.activated[s], physical_kg * 256, r);
                        }
                    }
                    if constexpr (SM::tail) {
                        tma_load_2d<1,false,G>(&activation.tail_x, st.tail_x, &sh.activated[s], physical_kg * 64, SM::tail_start + rank * SM::tail_rows);
                        if constexpr (U == 2)
                            tma_load_3d<1,false,G>(&activation.sf, st.tail_sf_x, &sh.activated[s], 0, physical_kg, SM::tail_start / 128);
                        else
                            tma_load_2d<1,false,G>(&activation.sf, st.tail_sf_x, &sh.activated[s], physical_kg * 256, SM::tail_start / 128);
                    }
                } else if (role == 2 && leader && (G == 1 || rank == 0)) {
                    Bar::wait(&sh.activated[s], phase);
                    Bar::wait(&sh.decoded[s], phase);
                    tcgen05_fence_after_thread_sync();
                    const auto operand = tcgen05_smem_desc<64*U>(&st);
                    const uint32_t sf = sh.tmem + SM::sf_base + (SM::scale_slots == 1 ? 0 : s) * SM::scale_cols;
#pragma unroll
                    for (int u = 0; u < U; ++u) {
#pragma unroll
                        for (int t = 0; t < terms; ++t)
#pragma unroll
                            for (int part = 0; part < SM::weight_parts; ++part)
                                tcgen05_cp_scale<G>(sf + (t * SM::weight_parts + part) * 4, st.sf_w[u][t][part]);
#pragma unroll
                        for (int p = 0; p < Panels; ++p) {
                            const int ticket = SM::panel_ring ? seq * Panels + p : seq;
                            const int slot = ticket % SM::slots;
                            const uint32_t d = sh.tmem + slot * SM::slot_cols + (SM::panel_ring ? 0 : p * T) + (SM::stream_k ? (seq & 1) * 128 : 0);
                            if (kg == 0 && u == 0 && (SM::panel_ring || p == 0) && ticket >= SM::slots) {
                                Bar::wait(&sh.acc_free[slot], ((ticket / SM::slots) - 1) & 1);
                                tcgen05_fence_after_thread_sync();
                            }
#pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                auto sx = sf + 8 * SM::weight_parts + (2 * p + h) * 4;
                                if constexpr (caches_sfa<Mode>)
                                    tcgen05_cp_scale<G>(sx, sh.panel_sfa[p][physical_kg + u][h]);
                                else
                                    tcgen05_cp_scale<G>(sx, st.sf_x[p][u][h]);
                                const int kbyte = u * 64 + h * 32;
#pragma unroll
                                for (int t = 0; t < terms; ++t)
                                    tcgen05_mma_mxf4nvf4<T,16,true,G,false,Integer && (P > 1)>(d,
                                        operand + (p * sizeof(st.x[0]) + kbyte) / 16,
                                        operand + (sizeof(st.x) + t * sizeof(st.w[0]) + kbyte) / 16,
                                        sx, sf + 4 * SM::weight_parts * t, 0, kg || u || h || t);
                            }
                            if constexpr (SM::paired208) {
                                if (kg + u + 1 == groups) {
                                    add_correction<G,T>(d, sum_operand<SM::sum_width>(sh.sums[m][p * 128]),
                                                        sum_operand<SM::neg_width>(meta.beta[0]));
                                    commit<G>(&sh.acc_ready[slot]);
                                }
                            }
                        }
                    }
                    if constexpr (SM::tail) {
                        const int slot = seq & 1;
                        if (!kg && seq >= 2) {
                            Bar::wait(&sh.acc_free[SM::slots + slot], ((seq / 2) - 1) & 1);
                            tcgen05_fence_after_thread_sync();
                        }
                        const uint32_t d = sh.tmem + SM::primary_cols + slot * 32;
#pragma unroll
                        for (int u = 0; u < U; ++u) {
#pragma unroll
                            for (int t = 0; t < terms; ++t)
                                if constexpr (G == 2) tcgen05_cp_scale<G>(sf + 24 + 4*t, st.tail_sf_w[u][t]);
#pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                tcgen05_cp_scale<G>(sf + 16 + 4*h, st.tail_sf_x[u][h]);
#pragma unroll
                                for (int t = 0; t < terms; ++t)
                                    tcgen05_mma_mxf4nvf4<32,16,true,G,Integer && (P > 1),false>(d,
                                        tcgen05_smem_desc<64*U>(st.w[t][0] + u*64 + h*32),
                                        tcgen05_smem_desc<64*U>(st.tail_x[0] + u*64 + h*32),
                                        sf + (G == 2 ? 24 : 0) + 4*t, sf + 16 + 4*h, 0, kg || u || h || t);
                            }
                        }
                    }
                    if constexpr (SM::split)
                        cutlass::arch::umma_arrive_multicast_no_elect(&sh.retired[s], 3);
                    else
                        commit<G>(&sh.retired[s]);
                    if (kg + U == count) {
                        if constexpr (!SM::paired208)
#pragma unroll
                        for (int p = 0; p < Panels; ++p) {
                            const int ticket = SM::panel_ring ? seq * Panels + p : seq;
                            const int slot = ticket % SM::slots;
                            const uint32_t d = sh.tmem + slot * SM::slot_cols + (SM::panel_ring ? 0 : p * T) + (SM::stream_k ? (seq & 1) * 128 : 0);
                            for (int j = 0; tile.end == groups && j < groups; j += 16)
                                add_correction<G,T>(d, sum_operand<SM::sum_width>(sh.sums[m][p * 128] + j),
                                                    sum_operand<SM::neg_width>(meta.beta[0] + j));
                            if (SM::panel_ring || p + 1 == Panels)
                                commit<G>(&sh.acc_ready[slot]);
                        }
                        if constexpr (SM::tail) {
                            const int slot = seq & 1;
                            const uint32_t d = sh.tmem + SM::primary_cols + slot * 32;
                            for (int j = 0; tile.end == groups && j < groups; j += 16)
                                add_correction<G,32>(d, sum_operand<SM::neg_width>(meta.beta[0] + j),
                                                     tcgen05_smem_desc<64>(sh.sums[0][Panels * 128] + j));
                            commit<G>(&sh.acc_ready[SM::slots + slot]);
                        }
                        if (m + 1 == Mtiles && job + SM::metadata_slots * stride < end_job)
                            commit<G>(&sh.meta_free[mb]);
                    }
                } else if (is_scale) {
                    if (iter >= S)
                        Bar::wait(&sh.retired[s], phase ^ 1);
                    if constexpr (SM::split) {
                        if (tid == 96)
                            Tx::expect_transaction(&sh.decoded[s], terms * SM::local_weights * 64 * U);
                    }
#pragma unroll
                    for (int u = 0; u < U; ++u) {
#pragma unroll
                        for (int i = 0; i < T; i += SM::scale_warps * 32) {
                            const int r = i + scale_lane;
                            if (r >= T) continue;
                            const int sw = SM::scale_width == 16 ? physical_kg + u : ((physical_kg + u) ^ ((r & 6) * 4));

                            constexpr float high = Integer ? (P == 1 ? 1.f : .5f) : (P <= 2 ? 1.f : .5f);
                            constexpr float low = P == 2 ? .25f : Integer && P == 4 ? fp::w8_low_scale : .0625f;
                            int code = (r % 32) * 4 + (r % 128) / 32;
                            uint32_t hi, lo = 0;
                            if constexpr (prepared_scales) {
                                const uint16_t pair = meta.scale_pair[r][sw];
                                hi = __byte_perm(pair, 0, 0x0000);
                                if constexpr (P > 1) lo = __byte_perm(pair, 0, 0x1111);
                            } else if constexpr (SM::rotated && SM::tail && P > 1) {
                                const float scale = float(meta.scale[r][sw]);
                                const __nv_fp8x2_e4m3 pair(make_float2(scale * high, scale * low));
                                hi = __byte_perm(pair.__x, 0, 0x0000);
                                lo = __byte_perm(pair.__x, 0, 0x1111);
                            } else {
                                const float scale = float(meta.scale[r][sw]);
                                hi = __nv_fp8_e4m3(scale * high).__x * 0x01010101u;
                                if constexpr (P > 1) lo = __nv_fp8_e4m3(scale * low).__x * 0x01010101u;
                            }
                            st.sf_w[u][0][r / 128][code] = hi;
                            if constexpr (P > 1) st.sf_w[u][1][r / 128][code] = lo;
                            if constexpr (SM::tail && G == 2) {
                                const int local = r - rank * weights;
                                if (unsigned(local) < weights) {
                                    const int dest = (local % 32) * 4 + local / 32;
                                    st.tail_sf_w[u][0][dest] = hi;
                                    if constexpr (P > 1) st.tail_sf_w[u][1][dest] = lo;
                                }
                            }
                        }
                        if (!prepared_scales && !(SM::tail && SM::rotated) && m == 0) {
#pragma unroll
                            for (int start = 0; start < weights; start += SM::scale_warps * 32) {
                                const int r = start + scale_lane;
                                if (r < weights) {
                                    const int src = weight_rank * weights + r;
                                    const int sw = (physical_kg + u) ^ (SM::neg_width == 16 ? (r & 4) * 2 : (r & 6) * 4);
                                    const float scale = float(meta.scale[src][SM::scale_width == 16 ? physical_kg + u : sw]);
                                    meta.beta[r][sw] = __float2bfloat16_rn(fmaf(center, scale,
                                        float(meta.neg[SM::local_neg ? r : src][sw])));
                                }
                            }
                        }
                    }
                    tma_fence_async_shared();
                    arrive_warp<G>(&sh.decoded[s]);
                } else if (role >= SM::decode_start) {
                    if (iter >= S)
                        Bar::wait(&sh.retired[s], phase ^ 1);
#pragma unroll
                    for (int u = 0; u < U; ++u) {
                        const int chunk = (iter * U + u) / Q, q = (kg + u) % Q;
                        const int raw = chunk % SM::raw_slots, raw_phase = (chunk / SM::raw_slots) & 1;
                        if (q == 0) Bar::wait(&sh.raw_full[raw], raw_phase);
#pragma unroll
                        for (int tile = role - SM::decode_start; tile < SM::local_weights / 8; tile += SM::decode_warps) {
                            const auto *src = sh.raw[raw][0][tile][q];
                            const int stride = SM::raw_stripes * Q * 64;
                            if constexpr (U == 1 && !SM::split)
                                fp::unpack<P,true,true,true,Integer>(st, src, stride, true, tile, {}, tile * Q + q);
                            else {
                                const auto v = fp::unpack_values<P,true,true,true,Integer>(src, stride, true, {}, tile * Q + q);
                                const int lane = tid & 31, offset = SM::split ? rank * SM::local_weights : 0;
                                const int row = tile * 8 + offset + (lane & 3) * 2 + ((lane >> 2) & 1);
                                const int byte = (u * 64 + (lane >> 3) * 16) ^ (U == 2 ? (row & 7) * 16 : (row & 6) * 8);
                                auto write_term = [&](int t, uint4 value) {
                                    auto *dst = reinterpret_cast<uint4 *>(st.w[t][row] + byte);
                                    *dst = value;
                                    if constexpr (SM::split)
                                        fp::store_peer(dst, value, rank ^ 1, &sh.decoded[s]);
                                };
                                write_term(0, v.hi);
                                if constexpr (P > 1) write_term(1, v.lo);
                            }
                        }
                        if constexpr (multicast) {
                            static_assert(Q == 1);
                            __syncwarp();
                            if ((tid & 31) == 0) {
                                Bar::arrive(&sh.raw_free[raw], 0u, 1u);
                                Bar::arrive(&sh.raw_free[raw], 1u, 1u);
                            }
                        } else if (q + 1 == Q)
                            arrive_warp<1>(&sh.raw_free[raw]);
                    }
                    tma_fence_async_shared();
                    arrive_warp<G>(&sh.decoded[s]);
                }
            }
        }
    }
    if (!SM::gate && tid == 128)
        tma_wait_store_group<0>();
}
#endif

#if !defined(__CUDA_ARCH__) || defined(__CUDA_ARCH_FEAT_SM110_ALL)
template <bool Integer, int G, int C, int T, int Panels, int S, int Mtiles, int Q, Pipeline Mode, int MinP = 1, int MaxP = 4, bool Plain = false, int FixedJobs = 0>
__device__ __forceinline__ void run_flip(const typename Shared<G,C,T,Panels,S,Mtiles,Q,Mode>::Map &maps,
                                         const ActivationMaps &activation, const MsGemm &g, int route) {
    using SM = Shared<G,C,T,Panels,S,Mtiles,Q,Mode>;
    extern __shared__ __align__(1024) unsigned char storage[];
    auto &sh = *reinterpret_cast<SM *>(storage);
    const int tid = threadIdx.x;
    if constexpr (SM::gate && SM::tail) {
        auto &tile = *reinterpret_cast<PersistentGateTile *>(sh.out);
        if (tid < 2) Bar::init(&tile.exchange[tid], 1);
    }
    if (tid < SM::raw_slots) {
        Bar::init(&sh.raw_full[tid], 1);
        Bar::init(&sh.raw_free[tid], SM::active_decoders * ((C != G && !SM::split) ? 2 : 1));
    }
    if (tid < S) {
        Bar::init(&sh.activated[tid], 1);
        Bar::init(&sh.decoded[tid], G * (SM::active_decoders + SM::scale_warps));
        Bar::init(&sh.retired[tid], SM::split ? 2 : 1);
    }
    if (tid < 2) {
        Bar::init(&sh.meta_ready[tid], 1);
        if constexpr ((SM::tail && SM::rotated && !SM::stream_k) || SM::narrow_paired)
            Bar::init(&sh.scale_ready[tid], SM::decode_warps);
        Bar::init(&sh.meta_free[tid], 1);
    }
    if (tid < SM::slots + (SM::tail ? 2 : 0)) {
        Bar::init(&sh.acc_ready[tid], 1);
        Bar::init(&sh.acc_free[tid], G * (tid < SM::slots ? SM::ep_warps : 4));
    }
    if (tid == 0) {
        Bar::init(&sh.sums_ready, 1);
        if constexpr (caches_sfa<Mode>) Bar::init(&sh.sfa_ready, 1);
        if constexpr (SM::overlap_input) Bar::init(&sh.sums_free, 4);
    }
    if (tid < 32)
        tcgen05_alloc<SM::columns,G>(smem(&sh.tmem));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    synchronize<C>();
    if constexpr (caches_sfa<Mode>) {
        static_assert(G == 2 && C == 2 && Panels == 2 && T == 160 && Mtiles == 1);
        if (tid == 32) {
            Tx::arrive_and_expect_tx(&sh.sfa_ready, sizeof(sh.panel_sfa));
            const auto *sfa = static_cast<const uint32_t *>(g.sfa);
#pragma unroll
            for (int p = 0; p < Panels; ++p) {
                const int token_block = p * C + blockIdx.x % C;
                ps::bulk(sfa + size_t(token_block) * 16 * 256, sh.panel_sfa[p],
                         sizeof(sh.panel_sfa[p]), &sh.sfa_ready);
            }
        }
    }
    load_sums(maps,sh,blockIdx.x % C);
    static_assert(!Plain || MinP == MaxP || (MinP == 3 && MaxP == 4));
    static_assert(!FixedJobs || MinP == MaxP);
    if constexpr (MinP == MaxP) {
        work<MinP,Integer,Plain,FixedJobs>(g,maps,activation,sh);
    } else if constexpr (MaxP == 2) {
        if (route == 1) work<1,Integer>(g,maps,activation,sh);
        else work<2,Integer>(g,maps,activation,sh);
    } else if constexpr (MinP == 3) {
        if (route == 3) work<3,Integer,Plain>(g,maps,activation,sh);
        else work<4,Integer,Plain>(g,maps,activation,sh);
    } else {
        const bool gate_epilogue = SM::gate && tid >= 128 && tid < SM::decode_start * 32;
        if constexpr (SM::gate) {
            if (gate_epilogue) gate_epilogue_jobs<Panels>(g, maps, sh);
        }
        if (!gate_epilogue) {
            switch (*g.route >> 1) {
                case 1: work<1,Integer>(g,maps,activation,sh); break;
                case 2: work<2,Integer>(g,maps,activation,sh); break;
                case 3: work<3,Integer>(g,maps,activation,sh); break;
                default: work<4,Integer>(g,maps,activation,sh);
            }
        }
    }
    tcgen05_fence_before_thread_sync();
    synchronize<C>();
    if constexpr (SM::gate) {
        auto &tile = *reinterpret_cast<PersistentGateTile *>(sh.out);
        // The four-warp epilogue still writes both 128-lane statistics groups.
        const unsigned logical_lane = tid - 128;
        const float2 stats = logical_lane < 256 ? tile.stats[logical_lane] : make_float2(0, 0);
        __syncthreads();
        auto &reduction = *reinterpret_cast<emboquant::gate_up::Tile *>(sh.out);
        static_assert(sizeof(reduction) <= sizeof(sh.out));
        emboquant::gate_up::finish(g, maps.output, reduction, stats.x, stats.y);
        synchronize<C>();
    }
    if (threadIdx.x < 32)
        tcgen05_dealloc<SM::columns,G>(sh.tmem);
}

#endif

// Register caps account for the number of resident warps in each SM subpartition.
template <bool Integer, int G, int C, int T, int Panels, int S, int Mtiles, int Q, Pipeline Mode,
          int MaxRegisters = (Mode == Pipeline::GateTail ? (Panels == 2 ? 128 : 96) : Mode == Pipeline::Gate || (Mode == Pipeline::PairedStreaming && G == 2 && Panels == 2)
                              || ((Mode == Pipeline::StreamingTail || Mode == Pipeline::RotatedTail) && Panels == 2) ? 80 :
                              Mode == Pipeline::StreamingTail || Mode == Pipeline::RotatedTail ||
                              Mode == Pipeline::K256Tail || Mode == Pipeline::StreamKTail ? 72 : 68)>
__global__ __maxnreg__(MaxRegisters) void persistent_flip_kernel(const __grid_constant__ typename Shared<G,C,T,Panels,S,Mtiles,Q,Mode>::Map maps, const __grid_constant__ MsGemm g) {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM110_ALL)
    __trap();
#else
    run_flip<Integer,G,C,T,Panels,S,Mtiles,Q,Mode>(maps,maps,g,0);
#endif
}

template <int U, int TailRows>
int make_activation_maps(const MsGemm &g, ActivationMaps &maps) {
    const int groups = g.k / 128;
    if constexpr (U == 2) {
        cuuint64_t dims[]{256, size_t(groups), size_t((g.m + 127) / 128)};
        cuuint64_t strides[]{1024, size_t(groups) * 1024};
        cuuint32_t box[]{256, U, 1}, step[]{1,1,1};
        if (cuTensorMapEncodeTiled(&maps.sf, CU_TENSOR_MAP_DATA_TYPE_UINT32, 3,
                                   const_cast<void *>(static_cast<const void *>(g.sfa)), dims, strides, box, step,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                   CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
            return cudaErrorInvalidValue;
    }
    if (ps::encode(maps.x, g.fp4, CU_TENSOR_MAP_DATA_TYPE_UINT8, groups*64, g.m, groups*64, 64*U, 128,
                   U == 2 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B) != CUDA_SUCCESS ||
        (U == 1 && ps::encode(maps.sf, g.sfa, CU_TENSOR_MAP_DATA_TYPE_UINT32, groups*256, (g.m+127)/128, groups*1024, 256, 1) != CUDA_SUCCESS)) return cudaErrorInvalidValue;
    if constexpr (TailRows != 0) {
        if (ps::encode(maps.tail_x, g.fp4, CU_TENSOR_MAP_DATA_TYPE_UINT8, groups*64, g.m, groups*64, 64*U, TailRows,
                       U == 2 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B) != CUDA_SUCCESS) return cudaErrorInvalidValue;
    }
    return cudaSuccess;
}

template <int G, int C, int T, int Panels, int S, int Mtiles, int Q, Pipeline Mode, int W8Groups = 0>
int make_flip_maps(const MsGemm &g, typename Shared<G,C,T,Panels,S,Mtiles,Q,Mode>::Map &maps) {
    using SM = Shared<G,C,T,Panels,S,Mtiles,Q,Mode>;
    const bool aligned_out = (reinterpret_cast<uintptr_t>(g.out) & 15u) == 0;
    const bool output_tma = !SM::gate && (aligned_out || !SM::unaligned_output);
    const int groups = g.k / 128, row_tiles = (g.n + 7) / 8;
    const int plane_row_tiles = (emboquant::effective_plane_rows(g.n, g.plane_rows) + 7) / 8;
    constexpr int U = SM::U;
    if (SM::scale_width == 16 && groups != 16) return cudaErrorNotSupported;
    if (const int rc = make_activation_maps<U, SM::tail ? SM::tail_rows : 0>(g, maps); rc != cudaSuccess)
        return rc;
    if (ps::encode(maps.sums, g.fp4_group_sums, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, groups, g.m, groups*4, SM::sum_width, 128) != CUDA_SUCCESS ||
        ps::encode(maps.scale, g.scales, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, groups, g.n, groups*2, SM::scale_width, T,
                   SM::scale_width == 16 ? CU_TENSOR_MAP_SWIZZLE_NONE : CU_TENSOR_MAP_SWIZZLE_64B) != CUDA_SUCCESS ||
        ps::encode(maps.neg, g.neg_sz, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, groups, g.n, groups*2, SM::neg_width, SM::neg_rows,
                   SM::neg_width == 16 ? CU_TENSOR_MAP_SWIZZLE_32B : CU_TENSOR_MAP_SWIZZLE_64B) != CUDA_SUCCESS ||
        (output_tma && ps::encode(maps.y, g.out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, g.n, g.m, g.n*2ull, 32, 128,
                   CU_TENSOR_MAP_SWIZZLE_64B) != CUDA_SUCCESS))
        return cudaErrorInvalidValue;
    if constexpr (SM::stream_k) {
        if (ps::encode(maps.partial, g.workspace, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, T, StreamKTail::rows * StreamKTail::compact_parts,
                       T * 2, 64, 128, CU_TENSOR_MAP_SWIZZLE_128B) != CUDA_SUCCESS) return cudaErrorInvalidValue;
    }
    if constexpr (SM::streaming) {
        if (output_tma && ps::encode(maps.wide_y, g.out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, g.n, g.m, g.n * 2ull, 64, 128,
                       CU_TENSOR_MAP_SWIZZLE_128B) != CUDA_SUCCESS)
            return cudaErrorInvalidValue;
    }
    if constexpr (SM::tail) {
        if (ps::encode(maps.tail_sums, g.fp4_group_sums, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, groups, g.m,
                       groups*4, SM::sum_width, SM::tail_rows) != CUDA_SUCCESS)
            return cudaErrorInvalidValue;
    }
    for (int p = 0; p < 4; ++p) {
        constexpr bool prefix_map = SM::wide || SM::tail || SM::streaming;
        static_assert(!prefix_map || SM::raw_stripes == SM::local_weights / 8);
        const size_t plane_words = size_t(plane_row_tiles) * groups * 64;
        const auto *src = static_cast<const uint32_t *>(g.planes) + (prefix_map ? 0 : p * plane_words);
        cuuint64_t dims[]{32, size_t(groups) * 2, size_t(row_tiles), 4};
        cuuint64_t strides[]{128, size_t(groups) * 256, plane_words * 4};
        // The narrow W2/W4 maps can also carry a four-group W8 prefix box.
        const int fetch = W8Groups && p == 3 ? W8Groups : SM::fetch_groups(p + 1);
        cuuint32_t box[]{32, unsigned(2 * fetch), SM::local_weights / 8, unsigned(p+1)}, step[]{1,1,1,1};
        if (cuTensorMapEncodeTiled(&maps.plane[p], CU_TENSOR_MAP_DATA_TYPE_UINT32, prefix_map ? 4 : 3,
                                   const_cast<uint32_t *>(src), dims, strides, box, step,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B,
                                   CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
            return cudaErrorInvalidValue;
    }
    return cudaSuccess;
}

template <bool Integer, int G, int C, int T, int Panels, int S, int Mtiles, int Q = 1, Pipeline Mode = Pipeline::Tile>
int launch(const MsGemm &g, cudaStream_t stream, const MsProducer *out = nullptr) {
    using SM = Shared<G,C,T,Panels,S,Mtiles,Q,Mode>;
    static_assert(sizeof(SM) <= 227*1024, "SM110a SMEM capacity");
    typename SM::Map maps{};
    const int workers = std::min(SM::gate ? g.n / 256 : (g.n + T - 1) / T, 20 / C);
    if constexpr (SM::gate) {
        static_assert(C == 2 && T == 128);
        static_assert(Mode != Pipeline::GateTail || Panels != 2 || SM::decode_start - 1 + SM::scale_warps + SM::decode_warps == 16);
        const int pairs = g.n / 256;
        maps.pairs_per_cluster = pairs / workers;
        maps.clusters_with_extra_pair = pairs % workers;
        maps.output = {static_cast<uint8_t *>(out->fp4), static_cast<uint8_t *>(out->sfa),
                       out->fp4_group_sums, out->thresholds, out->forced_bits, out->route,
                       static_cast<float2 *>(out->workspace), out->min_bits, out->mode,
                       out->hadamard_block, out->crest_weight,
                       static_cast<__nv_bfloat16 *>(out->value_out)};
    }
    if (const int rc = make_flip_maps<G,C,T,Panels,S,Mtiles,Q,Mode>(g, maps); rc != cudaSuccess) return rc;
    auto fn = persistent_flip_kernel<Integer,G,C,T,Panels,S,Mtiles,Q,Mode>;
    auto status = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(SM));
    if (status != cudaSuccess)
        return status;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {C,1,1};
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = C * workers;
    cfg.blockDim = (SM::decode_start - 1 + SM::scale_warps + SM::decode_warps) * 32;
    cfg.dynamicSmemBytes = sizeof(SM);
    cfg.attrs = C == 2 ? &attr : nullptr;
    cfg.numAttrs = C == 2 ? 1 : 0;
    cfg.stream = stream;
    return cudaLaunchKernelEx(&cfg, fn, maps, g);
}

// Narrow routes stage two QG128 groups per operand slot. The two wider
// routes keep three independent K128 stages. They share the launch geometry
// and read the route in the captured kernel on every replay.
using Narrow208 = Shared<2,2,208,1,2,1,2,Pipeline::K256Tail>;
using Wide208 = Shared<2,2,208,1,3,1,2,Pipeline::RotatedTail>;
__global__ __maxnreg__(72) void dual_208(const __grid_constant__ Maps narrow, const __grid_constant__ ActivationMaps wide,
                                         const __grid_constant__ MsGemm g) {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM110_ALL)
    __trap();
#else
    const int route = *g.route >> 1;
    if (route == 1 || route == 2)
        run_flip<true,2,2,208,1,2,1,2,Pipeline::K256Tail,1,2>(narrow,narrow,g,route);
    else
        run_flip<true,2,2,208,1,3,1,2,Pipeline::RotatedTail,3,4>(narrow,wide,g,route);
#endif
}
template <class Kernel, class WideMaps>
int launch_route_kernel(Kernel kernel, size_t bytes, int threads, const Maps &narrow,
                        const WideMaps &wide, const MsGemm &g, cudaStream_t stream) {
    auto rc = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (rc != cudaSuccess) return rc;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {2,1,1};
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = 20;
    cfg.blockDim = threads;
    cfg.dynamicSmemBytes = bytes;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    cfg.stream = stream;
    return cudaLaunchKernelEx(&cfg, kernel, narrow, wide, g);
}

int launch_dual_208(const MsGemm &g, cudaStream_t stream) {
    constexpr size_t bytes = sizeof(Narrow208) > sizeof(Wide208) ? sizeof(Narrow208) : sizeof(Wide208);
    static_assert(bytes <= 227*1024);
    static_assert(Narrow208::decode_start == Wide208::decode_start && Narrow208::decode_warps == Wide208::decode_warps);
    Maps narrow{};
    ActivationMaps wide{};
    int rc = make_flip_maps<2,2,208,1,2,1,2,Pipeline::K256Tail>(g,narrow);
    if (rc != cudaSuccess) return rc;
    rc = make_activation_maps<1,16>(g,wide);
    if (rc != cudaSuccess) return rc;
    constexpr int threads = (Narrow208::decode_start - 1 + Narrow208::scale_warps + Narrow208::decode_warps) * 32;
    return launch_route_kernel(dual_208, bytes, threads, narrow, wide, g, stream);
}

// The 512-token projection has 39 column tiles at T160 and 30 at T208.
// Every route shares the same 24-warp launch. W6 uses three full waves
// of T208 tiles. The cached-SFA plain path rotates four K128 groups at W8.
template <Pipeline Mode> using Narrow512 = Shared<2,2,160,2,2,1,2,Mode>;
using Wide512 = Shared<2,2,208,2,2,1,2,Pipeline::PairedStreaming>;
using Rotated512 = Shared<2,2,160,2,3,1,4,Pipeline::RotatedW8>;
struct Rotated512Maps : Maps { ActivationMaps eight; };
template <bool RotatedW8> using Upper512Maps = std::conditional_t<RotatedW8, Rotated512Maps, Maps>;

template <bool CacheSfa, bool Plain>
__global__ __maxnreg__(80) void paired_512(const __grid_constant__ Maps narrow,
                                           const __grid_constant__ Upper512Maps<CacheSfa && Plain> wide,
                                           const __grid_constant__ MsGemm g) {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM110_ALL)
    __trap();
#else
    const int route = *g.route >> 1;
    if (route == 1 || route == 2) {
        if constexpr (CacheSfa) {
            if (route == 1)
                run_flip<true,2,2,160,2,2,1,2,Pipeline::CachedSfaW2,1,1,Plain>(narrow, narrow, g, route);
            else
                run_flip<true,2,2,160,2,2,1,2,Pipeline::CachedSfaW4,2,2,Plain>(narrow, narrow, g, route);
        } else if constexpr (Plain) {
            if (route == 1)
                run_flip<true,2,2,160,2,2,1,2,Pipeline::Narrow160,1,1,true>(narrow, narrow, g, route);
            else
                run_flip<true,2,2,160,2,2,1,2,Pipeline::Narrow160,2,2,false,39>(narrow, narrow, g, route);
        } else
            run_flip<true,2,2,160,2,2,1,2,Pipeline::Narrow160,1,2>(narrow, narrow, g, route);
    } else if constexpr (CacheSfa && Plain) {
        if (route == 3)
            run_flip<true,2,2,208,2,2,1,2,Pipeline::PairedStreaming,3,3,true>(wide, wide, g, route);
        else
            run_flip<true,2,2,160,2,3,1,4,Pipeline::RotatedW8,4,4,true>(narrow, wide.eight, g, route);
    } else
        run_flip<true,2,2,208,2,2,1,2,Pipeline::PairedStreaming,3,4,Plain>(wide, wide, g, route);
#endif
}

template <bool CacheSfa, bool Plain = false> int launch_paired_512(const MsGemm &g, cudaStream_t stream) {
    constexpr Pipeline low_mode = CacheSfa ? Pipeline::CachedSfaW2 : Pipeline::Narrow160;
    using Low = Narrow512<low_mode>;
    using Mid = Narrow512<CacheSfa ? Pipeline::CachedSfaW4 : Pipeline::Narrow160>;
    constexpr bool rotated_w8 = CacheSfa && Plain;
    constexpr size_t bytes = std::max({sizeof(Low), sizeof(Mid), sizeof(Wide512), rotated_w8 ? sizeof(Rotated512) : size_t{0}});
    static_assert(bytes <= (rotated_w8 ? 227 : 226)*1024);
    if constexpr (rotated_w8) {
        static_assert(Rotated512::decode_start == Low::decode_start && Rotated512::decode_warps == Low::decode_warps &&
                      Rotated512::scale_warps == Low::scale_warps && Rotated512::active_decoders == 10);
        // Only x/sf and the W8 prefix extent differ from the low-width maps.
        static_assert(Rotated512::sum_width == Low::sum_width && Rotated512::scale_width == Low::scale_width &&
                      Rotated512::neg_width == Low::neg_width && Rotated512::neg_rows == Low::neg_rows &&
                      Rotated512::out_cols == Low::out_cols && Rotated512::local_weights == Low::local_weights);
    }
    static_assert(Low::decode_start == Mid::decode_start && Mid::decode_start == Wide512::decode_start);
    static_assert(Low::decode_warps == Mid::decode_warps && Mid::decode_warps == Wide512::decode_warps);
    static_assert(Low::scale_warps == Mid::scale_warps && Mid::scale_warps == Wide512::scale_warps);
    using LowStage = typename Low::PrimaryStage;
    using MidStage = typename Mid::PrimaryStage;
    static_assert(offsetof(LowStage, sf_w) % 512 == 0 && offsetof(MidStage, sf_w) % 512 == 0);
    Maps narrow{};
    Upper512Maps<rotated_w8> wide{};
    int rc = make_flip_maps<2,2,160,2,2,1,2,low_mode,rotated_w8 ? Rotated512::fetch_groups(4) : 0>(g, narrow);
    if (rc != cudaSuccess) return rc;
    rc = make_flip_maps<2,2,208,2,2,1,2,Pipeline::PairedStreaming>(g, wide);
    if (rc != cudaSuccess) return rc;
    constexpr int threads = (Low::decode_start - 1 + Low::scale_warps + Low::decode_warps) * 32;
    static_assert(threads == 768);
    if constexpr (rotated_w8) {
        rc = make_activation_maps<Rotated512::U,0>(g,wide.eight);
        if (rc != cudaSuccess) return rc;
    }
    return launch_route_kernel(paired_512<CacheSfa,Plain>, bytes, threads, narrow, wide, g, stream);
}
template <bool Integer> int select_shape(const MsGemm &g, cudaStream_t stream) {
    if (g.cta_group == 1)
        return g.m == 287 ? launch<Integer,1,1,64,3,4,1>(g,stream) : cudaErrorNotSupported;
    if (g.m == 512 && g.engine != 29) {
        if (g.n >= 16384)
            return launch<Integer,2,2,96,2,4,1,2>(g,stream);
        return launch<Integer,2,2,96,2,4,1>(g,stream);
    }
    if (g.m == 149)
        return launch<Integer,2,2,128,1,5,1>(g,stream);
    return launch<Integer,2,2,128,1,5,2>(g,stream);
}
template <Pipeline Stream, Pipeline Tail> int select_streaming(const MsGemm &g, cudaStream_t stream) {
    if (g.cta_group != 2) return cudaErrorNotSupported;
    if (g.m == 287 && g.k == 4096) return launch<true,2,2,208,1,3,1,2,Tail>(g,stream);
    if (g.k != 2048) return cudaErrorNotSupported;
    if (g.m == 149) return launch<true,2,2,160,1,4,1,4,Stream>(g,stream);
    if (g.m != 512) return cudaErrorNotSupported;
    if (g.n >= 16384) return launch<true,2,2,128,2,4,1,4,Stream>(g,stream);
    if constexpr (Stream == Pipeline::Streaming)
        return launch<true,2,2,160,2,2,1,2,Pipeline::PairedStreaming>(g,stream);
    return launch<true,2,2,160,2,3,1,4,Stream>(g,stream);
}
} // namespace

int ms_launch_persistent_gate(const MsGemm &g, const MsProducer &out, cudaStream_t stream) {
    if (g.m == 526 && g.k == 2048)
        return launch<true,2,2,128,2,3,1,1,Pipeline::GateTail>(g,stream,&out);
    if (g.m == 287 && g.k == 4096)
        return launch<true,2,2,128,1,3,1,2,Pipeline::GateTail>(g,stream,&out);
    if (g.m == 149 && g.k == 2048)
        return launch<true,2,2,128,1,4,1,2,Pipeline::Gate>(g,stream,&out);
    return cudaErrorNotSupported;
}

int ms_launch_persistent_flip(const MsGemm &g, cudaStream_t stream) {
    if (!g.fp4 || !g.sfa || !g.fp4_group_sums || !g.scales || !g.neg_sz || !g.planes || !g.out || !g.route ||
        g.activation || g.n <= 0 || (g.cta_group != 1 && g.cta_group != 2))
        return cudaErrorInvalidValue;
    if (g.cta_group == 2 && g.m > 512 && g.m <= 544 && g.k == 2048 && g.n % 8 == 0) {
        // Two primary panels span all 512 patch tokens. The transposed
        // accumulator uses the same decoded weights for 1..32 text tokens.
        // TMA zero-fills the final input rows, and tail stores check g.m.
        if (g.engine == 48)
            return launch<true,2,2,128,2,3,1,1,Pipeline::StreamingTail>(g,stream);
        if (g.engine == 52)
            return launch<true,2,2,128,2,3,1,1,Pipeline::RotatedTail>(g,stream);
    }
    if ((g.m != 149 && g.m != 287 && g.m != 512) || (g.k != 2048 && g.k != 4096) || g.n % 8)
        return cudaErrorNotSupported;
    if (g.engine == 61) {
        if (g.cta_group != 2 || !StreamKTail::supports(g.m, g.n, g.k))
            return cudaErrorNotSupported;
        if (!g.workspace || (reinterpret_cast<uintptr_t>(g.workspace) & 15u) ||
            g.workspace_bytes < StreamKTail::workspace_bytes(true))
            return cudaErrorInvalidValue;
        const int status = launch<true,2,2,256,1,3,1,2,Pipeline::StreamKTail>(g,stream);
        return status == cudaSuccess ? ps::reduce_compact_tail(g, stream) : status;
    }
    if (g.engine == 57) {
        if (g.cta_group == 2 && g.m == 287 && g.k == 4096 && g.n >= 12288)
            return launch_dual_208(g,stream);
        if (g.cta_group != 2 || g.m != 512 || g.k != 2048) return cudaErrorNotSupported;
        return launch<true,2,2,208,2,2,1,2,Pipeline::PairedStreaming>(g,stream);
    }
    if (g.engine == 34) {
        if (g.cta_group == 1)
            return g.m == 287 ? launch<true,1,1,104,3,3,1,1,Pipeline::Panel>(g,stream) : cudaErrorNotSupported;
        if (g.m == 287)
            return launch<true,2,2,128,2,4,1,1,Pipeline::Panel>(g,stream);
        if (g.k != 2048) return cudaErrorNotSupported;
        if (g.m == 149)
            return launch<true,2,2,128,1,3,1,2,Pipeline::Pair>(g,stream);
        return launch<true,2,2,128,2,3,1,1,Pipeline::Pair>(g,stream);
    }
    if (g.engine == 41) {
        if (g.cta_group == 1)
            return g.m == 287 ? launch<true,1,1,104,3,2,1,2,Pipeline::Lookahead>(g,stream) : cudaErrorNotSupported;
        if (g.m == 287)
            return launch<true,2,2,128,2,3,1,4,Pipeline::Lookahead>(g,stream);
        if (g.k != 2048) return cudaErrorNotSupported;
        if (g.m == 149)
            return launch<true,2,2,160,1,3,1,2,Pipeline::Lookahead>(g,stream);
        return launch<true,2,2,160,2,2,1,2,Pipeline::Lookahead>(g,stream);
    }
    if (g.engine == 44) {
        if (g.k != 2048 || g.cta_group != 2) return cudaErrorNotSupported;
        if (g.m == 149) return launch<true,2,2,208,1,2,1,2,Pipeline::Wide>(g,stream);
        return g.m == 512 ? launch<true,2,2,208,2,2,1,2,Pipeline::Wide>(g,stream) : cudaErrorNotSupported;
    }
    if (g.engine == 46) {
        if (g.m == 149 && g.k == 2048 && g.cta_group == 1)
            return launch<true,1,1,128,1,3,1,2,Pipeline::Tail32>(g,stream);
        if (g.m != 287 || g.k != 4096) return cudaErrorNotSupported;
        return g.cta_group == 1 ? launch<true,1,1,104,2,2,1,2,Pipeline::Tail32>(g,stream)
                                : launch<true,2,2,208,1,3,1,2,Pipeline::Tail32>(g,stream);
    }
    if (g.engine == 65) {
        if (g.cta_group != 2 || g.m != 512 || g.n != 6144 || g.k != 2048)
            return cudaErrorNotSupported;
        if (reinterpret_cast<uintptr_t>(g.sfa) % 16)
            return cudaErrorInvalidValue;
        if (!g.bias && !g.residual && (reinterpret_cast<uintptr_t>(g.out) & 15u) == 0)
            return launch_paired_512<true,true>(g,stream);
        return launch_paired_512<true>(g,stream);
    }
    if (g.engine == 48 && g.cta_group == 2 && g.m == 512 && g.n == 6144 && g.k == 2048) {
        const auto alignment = reinterpret_cast<uintptr_t>(g.out) | reinterpret_cast<uintptr_t>(g.sfa);
        if (!g.bias && !g.residual && (alignment & 15u) == 0)
            return launch_paired_512<false,true>(g,stream);
        return launch_paired_512<false>(g,stream);
    }
    if (g.engine == 48) return select_streaming<Pipeline::Streaming,Pipeline::StreamingTail>(g,stream);
    if (g.engine == 52 && g.cta_group == 2 && g.m == 287 && g.k == 4096 && g.n == 4096)
        return launch_dual_208(g,stream);
    if (g.engine == 52) return select_streaming<Pipeline::Rotated,Pipeline::RotatedTail>(g,stream);
    if (g.engine == 39)
        return g.m == 512 && g.k == 2048 && g.cta_group == 2
            ? launch<true,2,2,128,2,5,1,1,Pipeline::Panel>(g,stream) : cudaErrorNotSupported;
    if (g.engine == 37) {
        if (g.cta_group != 2) return cudaErrorNotSupported;
        return g.m == 149 ? launch<true,1,2,128,1,4,1,1,Pipeline::Split>(g,stream)
                          : launch<true,1,2,128,2,3,1,1,Pipeline::Split>(g,stream);
    }
    if (g.engine == 30) {
        if (g.cta_group != 2)
            return cudaErrorNotSupported;
        return g.m == 149 ? launch<true,1,2,128,1,4,1>(g,stream) : launch<true,1,2,128,1,4,2>(g,stream);
    }
    if (g.engine == 29 && g.cta_group != 2)
        return cudaErrorNotSupported;
    return g.engine == 27 ? select_shape<false>(g,stream) : select_shape<true>(g,stream);
}
