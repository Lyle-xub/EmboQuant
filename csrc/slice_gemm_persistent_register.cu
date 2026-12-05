// Persistent progressive NVFP4. Each cluster owns a column of weight
// tiles and consumes all token tiles before advancing to its next column.
#include "emboquant/persistent_umma.cuh"
#include "emboquant/stream_k_tail.cuh"
#include "emboquant/register_fp4.cuh"
#include "emboquant/unary_epilogue.cuh"
#include <cute/arch/copy_sm100.hpp>
#include <humming/utils/ptx/shared.cuh>

namespace {
namespace ps = emboquant::persistent;
namespace fp = emboquant::register_fp4;
using namespace emboquant::umma;
using ps::Bar;
using ps::Tx;

struct Maps : ps::Maps {
    CUtensorMap plane[4];
};

template <int G, int T, int Panels> struct Shared {
    // M149 consumes one token tile. Stage two consecutive QG128 groups per
    // plane transfer, then reuse the same storage for the two decoded terms.
    static constexpr bool inplace = T == 152 || T == 160;
    static constexpr int Q = inplace ? 2 : 1, stages = inplace ? (Panels == 2 ? 2 : 3) : (Panels >= 3 ? 3 : 4);
    static constexpr int decode_threads = inplace ? 512 : 256;
    static constexpr int output_rows = inplace ? 16 : 32;
    static constexpr int max_groups = inplace ? 16 : 32;
    static constexpr int tokens = T / G, parts = (T + 127) / 128;
    static constexpr int OC = T * Panels, OB = Panels == 1 ? 2 : 1;
    static constexpr int raw_slots = inplace ? stages : 2;
    static constexpr int scales = Q * (8 + Panels * 8 * parts);
    static constexpr int columns = static_next_power_of_2(OC * OB + stages * scales);
    static_assert(columns <= 512);
    struct alignas(1024) Stage {
        alignas(1024) uint8_t x[Panels][tokens][64 * Q];
        union alignas(1024) {
            uint8_t w[2][128][64 * Q];
            uint32_t packed[4][16][Q][64];
        };
        alignas(16) uint32_t sf_x[Panels][parts][Q][2][128], sf_w[Q][2][128];
    } ring[stages];
    struct SeparateRaw {
        alignas(128) uint32_t words[2][4][16][Q][64];
    };
    struct EmptyRaw {};
    std::conditional_t<inplace, EmptyRaw, SeparateRaw> raw;
    // Column parity and token-tile parity advance independently.
    // Two scale bytes per channel/group hold the coefficients for both terms.
    alignas(16) uint16_t scale[2][max_groups][128];
    alignas(512) __nv_bfloat16 beta[2][128][32], sums[2][Panels][tokens][32];
    alignas(1024) __nv_bfloat16 swizzled[2][2][output_rows][64];
    uint64_t raw_full[raw_slots], raw_free[raw_slots], activated[stages], ready[stages], retired[stages];
    uint64_t sums_ready[2], sums_free[2], meta_free[2], acc_ready[OB], acc_free[OB];
    uint32_t tmem;
};

#if !defined(__CUDA_ARCH__) || defined(__CUDA_ARCH_FEAT_SM110_ALL)
template <int G> __device__ __forceinline__ void warp_arrive(uint64_t *bar) {
    __syncwarp();
    if ((threadIdx.x & 31) == 0)
        ps::cluster_arrive<G>(bar);
}

// The physical plane interleaves eight rows for each group of 16 weights.
// Each half-warp reads a contiguous 128B span with LDS.64, then a single
// cross-lane exchange forms a 16B K-major output for one weight row.
template <int P> struct Packet {
    uint32_t first[P], second[P];
};

template <int Q, int P> __device__ __forceinline__ void read_packet(Packet<P> &packet, const uint32_t *src) {
    const int lane = threadIdx.x & 31, side = (lane >> 2) & 1;
#pragma unroll
    for (int p = 0; p < P; ++p) {
        uint2 v = *reinterpret_cast<const uint2 *>(src + p * (16 * Q * 64) + lane * 2);
        packet.first[p] = side ? v.y : v.x;
        packet.second[p] = __shfl_xor_sync(0xffffffff, side ? v.x : v.y, 4);
    }
}
template <int Q, int P, bool Integer, class St>
__device__ __forceinline__ void decode(St &st, const Packet<P> &packet, int tile, int q) {
    const int lane = threadIdx.x & 31, side = (lane >> 2) & 1;
    const auto &first = packet.first;
    const auto &second = packet.second;
    const auto a = Integer ? fp::integer_pair<P>(first) : fp::transcode<P, true>(first, {});
    const auto b = Integer ? fp::integer_pair<P>(second) : fp::transcode<P, true>(second, {});
    const int row = tile * 8 + (lane & 3) * 2 + side;
    const int byte = ((lane >> 3) * 16 + q * 64) ^ (Q == 2 ? (row & 7) * 16 : (row & 6) * 8);
    auto combine = [side](uint2 a, uint2 b) {
        return side ? make_uint4(b.x, b.y, a.x, a.y) : make_uint4(a.x, a.y, b.x, b.y);
    };
    *reinterpret_cast<uint4 *>(st.w[0][row] + byte) = combine(a.hi, b.hi);
    if constexpr (P > 1)
        *reinterpret_cast<uint4 *>(st.w[1][row] + byte) = combine(a.lo, b.lo);
}

template <int P, bool Integer, int Pitch, class SM>
__device__ __forceinline__ void prepare_weights(const MsGemm &g, SM &sh, int mb, int n0, int groups, int w, int first = 0) {
    // Vectorize the coalesced metadata loads across K. Swizzle the compact
    // transposed scale table so each four-weight transaction uses new banks.
    for (int i = w; i < 128 * Pitch / 2; i += SM::decode_threads) {
        const int r = i / (Pitch / 2), j = (i % (Pitch / 2)) * 2;
        float2 scale{}, neg{};
        if (first + j < groups && n0 + r < g.n) {
            const size_t index = size_t(n0 + r) * groups + first + j;
            auto load_two = [=](const void *ptr, size_t i) {
                const auto *v = static_cast<const half *>(ptr) + i;
                if (first + j + 1 < groups && (reinterpret_cast<uintptr_t>(v) & 3u) == 0)
                    return __half22float2(*reinterpret_cast<const half2 *>(v));
                return make_float2(float(v[0]), first + j + 1 < groups ? float(v[1]) : 0.f);
            };
            scale = load_two(g.scales, index);
            neg = load_two(g.neg_sz, index);
        }
        auto pack_scale = [](float s) {
            constexpr float a = Integer ? (P == 1 ? 1.f : .5f) : (P <= 2 ? 1.f : .5f);
            unsigned hi = __nv_fp8_e4m3(s * a).__x, lo = 0;
            if constexpr (P > 1)
                lo = __nv_fp8_e4m3(s * (P == 2 ? .25f : Integer && P == 4 ? fp::w8_low_scale : .0625f)).__x;
            return uint16_t(hi | (lo << 8));
        };
        sh.scale[mb][j][r ^ (2 * j)] = pack_scale(scale.x);
        sh.scale[mb][j + 1][r ^ (2 * (j + 1))] = pack_scale(scale.y);
        constexpr float center = !Integer || P == 1 ? 2.f : P == 2 ? 2.125f : P == 3 ? 2.03125f : 2.25f;
        *reinterpret_cast<__nv_bfloat162 *>(sh.beta[mb][r] + (j ^ ((r & 6) * 4))) =
            __floats2bfloat162_rn(fmaf(center, scale.x, neg.x), fmaf(center, scale.y, neg.y));
    }
    asm volatile("bar.sync 2,%0;" :: "n"(SM::decode_threads) : "memory");
}

template <int Pitch, int G, int T, int Panels>
__device__ __forceinline__ void prepare_sums(const MsGemm &g, Shared<G, T, Panels> &sh, int sb, int m0, int rank, int groups, int first = 0) {
    constexpr int tokens = T / G;
    for (int i = threadIdx.x & 31; i < Panels * tokens * Pitch / 4; i += 32) {
        const int u = i / (Pitch / 4), j = (i % (Pitch / 4)) * 4;
        const int r = u % tokens, panel = u / tokens, row = m0 + panel * T + rank * tokens + r;
        float4 v{};
        if (row < g.m && first + j < groups) {
            const float *src = g.fp4_group_sums + size_t(row) * groups + first + j;
            if (first + j + 3 < groups && (reinterpret_cast<uintptr_t>(src) & 15u) == 0)
                v = *reinterpret_cast<const float4 *>(src);
            else
                v = make_float4(src[0], first + j + 1 < groups ? src[1] : 0.f, first + j + 2 < groups ? src[2] : 0.f, first + j + 3 < groups ? src[3] : 0.f);
        }
        auto a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
        *reinterpret_cast<uint2 *>(sh.sums[sb][panel][r] + (j ^ ((r & 6) * 4))) =
            make_uint2(*reinterpret_cast<const uint32_t *>(&a), *reinterpret_cast<const uint32_t *>(&b));
    }
    tma_fence_async_shared();
    warp_arrive<G>(&sh.sums_ready[sb]);
}

using ps::transpose_bf16;

template <int G, int T, class SM>
__device__ __forceinline__ void store_plain_panel(const ps::Maps &maps, SM &sh, int n0, int m0, int ep, int &iter,
                                                  uint32_t d, uint64_t *release) {
    for (int j = 0; j < T; j += SM::output_rows, ++iter) {
        const int page = iter & 1, rows = min(SM::output_rows, T - j);
        if (ep == 0 && iter >= 2)
            tma_wait_store_group<1, true>();
        asm volatile("bar.sync 1,128;" ::: "memory");
        for (int h = 0; h < rows; h += 16) {
            uint32_t v[16];
            const uint32_t addr = d + j + h + ((ep & 96) << 16);
            if (h + 8 < rows)
                cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b16x::copy(addr, v[0], v[1], v[2], v[3], v[4], v[5],
                                                                          v[6], v[7], v[8], v[9], v[10], v[11], v[12],
                                                                          v[13], v[14], v[15]);
            else
                tcgen05_ld_32x32b_x8(addr, v);
            tcgen05_wait_ld();
            if (release && j + h + 16 >= T) {
                tcgen05_fence_before_thread_sync();
                asm volatile("bar.sync 1,128;" ::: "memory");
                if (ep == 0)
                    ps::cluster_arrive<G>(release);
            }
#pragma unroll
            for (int i = 0; i < 16; i += 8) {
                if (h + i >= rows)
                    continue;
                const int row = h + i + (ep & 7);
                auto *dst = sh.swizzled[page][ep / 64][row] + ((ep & 56) ^ ((row & 7) * 8));
                *reinterpret_cast<uint4 *>(dst) = transpose_bf16(v + i, ep);
            }
        }
        tma_fence_async_shared();
        asm volatile("bar.sync 1,128;" ::: "memory");
        if (ep == 0) {
            const auto *map = rows == SM::output_rows ? &maps.out : &maps.out_tail;
            tma_store_2d(sh.swizzled[page][0], map, n0, m0 + j);
            tma_store_2d(sh.swizzled[page][1], map, n0 + 64, m0 + j);
            tma_commit_store_group();
        }
    }
}

template <int G, int T>
__device__ __forceinline__ void store_fused_panel(const MsGemm &g, int n0, int m0, int ep, uint32_t d,
                                                  uint64_t *release) {
    const int col = n0 + ep;
    for (int j = 0; j < T; j += 8) {
        uint32_t v[8];
        tcgen05_ld_32x32b_x8(d + j + ((ep & 96) << 16), v);
        tcgen05_wait_ld();
        if (release && j + 8 == T) {
            tcgen05_fence_before_thread_sync();
            asm volatile("bar.sync 1,128;" ::: "memory");
            if (ep == 0)
                ps::cluster_arrive<G>(release);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = m0 + j + i;
            if (row < g.m && col < g.n) {
                const size_t idx = size_t(row) * g.n + col;
                float value = __uint_as_float(v[i]);
                if (g.bias)
                    value += float(static_cast<const __nv_bfloat16 *>(g.bias)[col]);
                if (g.residual)
                    value += float(static_cast<const __nv_bfloat16 *>(g.residual)[idx]);
                if (g.activation)
                    value = emboquant::unary_epilogue::apply(value, g.activation);
                static_cast<__nv_bfloat16 *>(g.out)[idx] = __float2bfloat16_rn(value);
            }
        }
    }
}

template <int G, int T, int Panels>
__device__ __forceinline__ void store_panels(const MsGemm &g, const Maps &maps, Shared<G, T, Panels> &sh, int seq,
                                             int n0, int m0, int ep, int &iter) {
    using SM = Shared<G, T, Panels>;
    const int ab = seq % SM::OB;
    Bar::wait(&sh.acc_ready[ab], (seq / SM::OB) & 1);
    tcgen05_fence_after_thread_sync();
#pragma unroll
    for (int panel = 0; panel < Panels; ++panel) {
        uint32_t d = sh.tmem + ab * SM::OC + panel * T;
        uint64_t *release = panel == Panels - 1 ? &sh.acc_free[ab] : nullptr;
        if (maps.store_tma)
            store_plain_panel<G, T>(maps, sh, n0, m0 + panel * T, ep, iter, d, release);
        else
            store_fused_panel<G, T>(g, n0, m0 + panel * T, ep, d, release);
    }
}

template <int G, int T> __device__ __forceinline__ void correct(uint32_t d, uint64_t a, uint64_t b) {
    constexpr uint32_t desc = (1u << 4) | (1u << 7) | (1u << 10) | ((T / 8) << 17) | (G << 27);
    if constexpr (G == 1)
        asm volatile("{.reg .pred p; setp.eq.u32 p,0,0; tcgen05.mma.cta_group::1.kind::f16 "
                     "[%0],%1,%2,%3,{%4,%4,%4,%4},p;}" ::"r"(d),
                     "l"(a), "l"(b), "r"(desc), "r"(0u)
                     : "memory");
    else
        asm volatile("{.reg .pred p; setp.eq.u32 p,0,0; tcgen05.mma.cta_group::2.kind::f16 "
                     "[%0],%1,%2,%3,{%4,%4,%4,%4,%4,%4,%4,%4},p;}" ::"r"(d),
                     "l"(a), "l"(b), "r"(desc), "r"(0u)
                     : "memory");
}

template <int P, bool Integer, bool Paged, int G, int T, int Panels>
__device__ void work(const MsGemm &g, const Maps &maps, Shared<G, T, Panels> &sh) {
    using SM = Shared<G, T, Panels>;
    using Stage = typename SM::Stage;
    constexpr int Q = SM::Q, stages = SM::stages, decode_threads = SM::decode_threads;
    constexpr int terms = P == 1 ? 1 : 2;
    constexpr int workers = 20 / G;
    const int rank = blockIdx.x % G, tid = threadIdx.x, role = tid / 32;
    const int mc = (g.m + T * Panels - 1) / (T * Panels);
    const int groups = (g.k + 127) / 128, chunks = groups / Q;
    const int nc = (g.n + 128 * G - 1) / (128 * G);
    constexpr int page_groups = SM::max_groups;
    const int pages = (groups + page_groups - 1) / page_groups;
    int iter = 0, seq = 0, epi_iter = 0, column_epoch = 0;
    for (int col = blockIdx.x / G; col < nc; col += workers, ++column_epoch) {
        const int mb = column_epoch & 1;
        int n0 = (col * G + rank) * 128;
        for (int m = 0; m < mc; ++m, ++seq) {
            const int m0 = m * (T * Panels), ab = seq % SM::OB;
            const int sb = mc <= 2 ? m : (seq & 1);
            if (role >= 4 && role < 8) {
                store_panels(g,maps,sh,seq,n0,m0,tid - 128,epi_iter);
                continue;
            }
            if (role == 1 && m == 0 && col + workers < nc) {
                int next = n0 + workers * G * 128;
                const int entries = max(0, min(128, g.n - next)) * groups;
                for (int i = (tid & 31) * 64; i < entries; i += 32 * 64) {
                    const size_t idx = size_t(next) * groups + i;
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(static_cast<const half *>(g.scales) + idx));
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(static_cast<const half *>(g.neg_sz) + idx));
                }
            }
            if (role == 3) {
                if constexpr (Paged) {
                    for (int page = 0; page < pages; ++page) {
                        const int ticket = seq * pages + page, slot = ticket & 1;
                        if (ticket >= 2)
                            Bar::wait(&sh.sums_free[slot], ((ticket >> 1) - 1) & 1);
                        prepare_sums<page_groups>(g, sh, slot, m0, rank, groups, page * page_groups);
                    }
                    continue;
                }
                // All columns use the same one or two activation sum tiles.
                if (mc <= 2 && column_epoch)
                    continue;
                if (seq >= 2)
                    Bar::wait(&sh.sums_free[sb], ((seq >> 1) - 1) & 1);
                if (groups <= 16)
                    prepare_sums<16>(g, sh, sb, m0, rank, groups);
                else
                    prepare_sums<32>(g, sh, sb, m0, rank, groups);
                continue;
            }
            if (!Paged && role >= 8 && m == 0) {
                if (column_epoch >= 2)
                    Bar::wait(&sh.meta_free[mb], ((column_epoch >> 1) - 1) & 1);
                if (groups <= 16)
                    prepare_weights<P, Integer, 16>(g, sh, mb, n0, groups, tid - 256);
                else
                    prepare_weights<P, Integer, 32>(g, sh, mb, n0, groups, tid - 256);
            }
            for (int z = 0; z < chunks; ++z, ++iter) {
                const int kg = z * Q, s = iter % stages, phase = (iter / stages) & 1;
                const int raw_slot = iter % SM::raw_slots, raw_phase = (iter / SM::raw_slots) & 1;
                // Each page covers 16 or 32 QG128 groups. The correction MMA
                // retires both metadata operands before either producer wraps.
                const int page = kg / page_groups, ticket = seq * pages + page;
                const int metadata = Paged ? ticket & 1 : mb;
                const int sum_slot = Paged ? metadata : sb;
                if constexpr (Paged) {
                    if (role >= 8 && kg % page_groups == 0) {
                        if (ticket >= 2)
                            Bar::wait(&sh.sums_free[metadata], ((ticket >> 1) - 1) & 1);
                        prepare_weights<P, Integer, page_groups>(g, sh, metadata, n0, groups, tid - 256, kg);
                    }
                }
                Stage &st = sh.ring[s];
                uint32_t (*raw)[16][Q][64];
                if constexpr (SM::inplace)
                    raw = st.packed;
                else
                    raw = sh.raw.words[raw_slot];
                if (tid == 0) {
                    if (iter >= SM::raw_slots) {
                        auto *free = SM::inplace ? &sh.retired[s] : &sh.raw_free[raw_slot];
                        Bar::wait(free, raw_phase ^ 1);
                    }
                    Tx::arrive_and_expect_tx(&sh.raw_full[raw_slot], P * sizeof(raw[0]));
#pragma unroll
                    for (int p = 0; p < P; ++p)
                        tma_load_2d(&maps.plane[p], raw[p], &sh.raw_full[raw_slot], kg * 64, n0 / 8);
                } else if (tid == 32) {
                    if (iter >= stages)
                        Bar::wait(&sh.retired[s], phase ^ 1);
                    unsigned bytes = sizeof(st.x);
#pragma unroll
                    for (int panel = 0; panel < Panels; ++panel)
                        if ((m0 + panel * T) % 128 == 0)
                            bytes += sizeof(st.sf_x[panel]);
                    if (rank == 0)
                        Tx::arrive_and_expect_tx(&sh.activated[s], G * bytes);
#pragma unroll
                    for (int panel = 0; panel < Panels; ++panel) {
                        int base = m0 + panel * T;
                        tma_load_2d<1, false, G>(&maps.x, st.x[panel], &sh.activated[s], kg * 64,
                                                 base + rank * SM::tokens);
                        if (base % 128 == 0)
                            tma_load_2d<1, false, G>(&maps.sf, st.sf_x[panel], &sh.activated[s], kg * 128, base / 128);
                    }
                } else if (tid == 64 && rank == 0) {
                    if (z == 0 && seq >= SM::OB)
                        Bar::wait(&sh.acc_free[ab], (seq / SM::OB - 1) & 1);
                    Bar::wait(&sh.activated[s], phase);
                    Bar::wait(&sh.ready[s], phase);
                    tcgen05_fence_after_thread_sync();
                    const uint32_t d = sh.tmem + ab * SM::OC, sf = sh.tmem + SM::OC * SM::OB + s * SM::scales;
#pragma unroll
                    for (int q = 0; q < Q; ++q) {
                        const uint32_t wsf = sf + q * (SM::scales / Q);
#pragma unroll
                        for (int t = 0; t < terms; ++t)
                            tcgen05_cp_scale<G>(wsf + 4 * t, st.sf_w[q][t]);
#pragma unroll
                        for (int panel = 0; panel < Panels; ++panel) {
#pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                const uint32_t xsf = wsf + 8 + (2 * panel + h) * 4 * SM::parts;
#pragma unroll
                                for (int part = 0; part < SM::parts; ++part)
                                    tcgen05_cp_scale<G>(xsf + 4 * part, st.sf_x[panel][part][q][h]);
#pragma unroll
                                for (int t = 0; t < terms; ++t)
                                    tcgen05_mma_mxf4nvf4<T, 16, true, G, Integer && (P > 1)>(
                                        d + panel * T, tcgen05_smem_desc<64 * Q>(st.w[t][0] + q * 64 + h * 32),
                                        tcgen05_smem_desc<64 * Q>(st.x[panel][0] + q * 64 + h * 32), wsf + 4 * t, xsf, 0,
                                        z || q || h || t);
                            }
                        }
                    }
                    commit<G>(&sh.retired[s]);
                    const bool last = z + 1 == chunks;
                    if (last || (Paged && (kg + Q) % page_groups == 0)) {
                        if (Paged || mc > 2 || !column_epoch)
                            Bar::wait(&sh.sums_ready[sum_slot], ((Paged ? ticket : seq) >> 1) & 1);
                        tcgen05_fence_after_thread_sync();
#pragma unroll
                        for (int panel = 0; panel < Panels; ++panel)
                            for (int j = 0; j < (Paged ? min(groups - page * page_groups, page_groups) : groups); j += 16)
                                correct<G, T>(d + panel * T, tcgen05_smem_desc<64>(sh.beta[metadata][0] + j),
                                              tcgen05_smem_desc<64>(sh.sums[sum_slot][panel][0] + j));
                        if (last) commit<G>(&sh.acc_ready[ab]);
                        if (Paged || (mc > 2 && (m + 2 < mc || col + workers < nc)))
                            commit<G>(&sh.sums_free[sum_slot]);
                        if (!Paged && m + 1 == mc && col + 2 * workers < nc)
                            commit<G>(&sh.meta_free[mb]);
                    }
                } else if (role >= 8) {
                    const int w = tid - 256;
                    if (iter >= stages)
                        Bar::wait(&sh.retired[s], phase ^ 1);
                    if (w < Q * 128) {
                        int q = w / 128, code = w % 128;
                        int r = code / 4 + (code % 4) * 32;
                        const int local = (Paged ? kg % page_groups : kg) + q;
                        const uint16_t scale = sh.scale[metadata][local][r ^ (2 * local)];
                        st.sf_w[q][0][code] = (scale & 255) * 0x01010101u;
                        if constexpr (P > 1)
                            st.sf_w[q][1][code] = (scale >> 8) * 0x01010101u;
#pragma unroll
                        for (int panel = 0; panel < Panels; ++panel) {
                            if ((m0 + panel * T) % 128 == 0)
                                continue;
#pragma unroll
                            for (int part = 0; part < SM::parts; ++part) {
                                int row = m0 + panel * T + 128 * part + r;
#pragma unroll
                                for (int h = 0; h < 2; ++h) {
                                    size_t base = (size_t(row / 128) * groups + kg + q) * 256 + h * 128;
                                    st.sf_x[panel][part][q][h][code] =
                                        row < g.m && 128 * part + r < T
                                            ? static_cast<const uint32_t *>(g.sfa)[base + (row % 32) * 4 + (row % 128) / 32]
                                            : 0;
                                }
                            }
                        }
                    }
                    Bar::wait(&sh.raw_full[raw_slot], raw_phase);
#pragma unroll
                    for (int tile = w / 32; tile < 16; tile += decode_threads / 32) {
                        Packet<P> pending[Q];
#pragma unroll
                        for (int k = 0; k < Q; ++k)
                            read_packet<Q>(pending[k], raw[0][tile][k]);
                        if constexpr (SM::inplace) {
                            // Each warp owns eight channels. Read every source
                            // plane into registers before any warp overwrites it.
                            asm volatile("bar.sync 3,%0;" :: "n"(decode_threads) : "memory");
                        }
#pragma unroll
                        for (int k = 0; k < Q; ++k)
                            decode<Q, P, Integer>(st, pending[k], tile, k);
                    }
                    if constexpr (!SM::inplace)
                        warp_arrive<1>(&sh.raw_free[raw_slot]);
                    tma_fence_async_shared();
                    warp_arrive<G>(&sh.ready[s]);
                }
            }
        }
    }
    if (tid == 128 && maps.store_tma)
        tma_wait_store_group<0>();
}
#endif

template <int G, int T, int Panels, bool Integer, bool Paged>
__global__ __maxnreg__(72) void persistent_register_kernel(const __grid_constant__ Maps maps, MsGemm g) {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM110_ALL)
    __trap();
#else
    using SM = Shared<G, T, Panels>;
    extern __shared__ __align__(1024) unsigned char storage[];
    auto &sh = *reinterpret_cast<SM *>(storage);
    const int t = threadIdx.x;
    const int prefix = *g.route >> 1;
    if (t < SM::raw_slots) {
        Bar::init(&sh.raw_full[t], 1);
        Bar::init(&sh.raw_free[t], SM::decode_threads / 32);
    }
    if (t < SM::stages) {
        Bar::init(&sh.activated[t], 1);
        Bar::init(&sh.ready[t], G * SM::decode_threads / 32);
        Bar::init(&sh.retired[t], 1);
    }
    if (t < SM::OB) {
        Bar::init(&sh.acc_ready[t], 1);
        Bar::init(&sh.acc_free[t], G);
    }
    if (t < 2) {
        Bar::init(&sh.sums_ready[t], G);
        Bar::init(&sh.sums_free[t], 1);
        Bar::init(&sh.meta_free[t], 1);
    }
    if (t < 32)
        tcgen05_alloc<SM::columns, G>(smem(&sh.tmem));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    synchronize<G>();
    switch (prefix) {
    case 1: work<1, Integer, Paged>(g, maps, sh); break;
    case 2: work<2, Integer, Paged>(g, maps, sh); break;
    case 3: work<3, Integer, Paged>(g, maps, sh); break;
    default: work<4, Integer, Paged>(g, maps, sh);
    }
    tcgen05_fence_before_thread_sync();
    synchronize<G>();
    if (threadIdx.x < 32)
        tcgen05_dealloc<SM::columns, G>(sh.tmem);
#endif
}

template <int G, int T, int Panels = 1, bool Integer = false, bool Paged = false> int launch(const MsGemm &g, cudaStream_t stream) {
    using SM = Shared<G, T, Panels>;
    constexpr int Q = SM::Q;
    static_assert(sizeof(SM) <= 227 * 1024, "SM110a per-block shared memory limit");
    Maps maps{};
    const int groups = (g.k + 127) / 128, row_tiles = (g.n + 7) / 8;
    const int plane_row_tiles = (emboquant::effective_plane_rows(g.n, g.plane_rows) + 7) / 8;
    if (ps::encode(maps.x, g.fp4, CU_TENSOR_MAP_DATA_TYPE_UINT8, groups * 64, g.m, groups * 64, 64 * Q, SM::tokens,
                   (Q == 2 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B)) != CUDA_SUCCESS ||
        ps::encode(maps.sf, g.sfa, CU_TENSOR_MAP_DATA_TYPE_UINT64, groups * 128, (g.m + 127) / 128, groups * 1024,
                   Q * 128, SM::parts) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    for (int p = 0; p < 4; ++p) {
        const uint32_t *base = static_cast<const uint32_t *>(g.planes) + size_t(p) * plane_row_tiles * groups * 64;
        if (ps::encode(maps.plane[p], base, CU_TENSOR_MAP_DATA_TYPE_UINT32, groups * 64, row_tiles, groups * 256,
                       Q * 64, 16) != CUDA_SUCCESS)
            return cudaErrorInvalidValue;
    }
    maps.store_tma = !g.bias && !g.residual && !g.activation && g.n % 8 == 0 && reinterpret_cast<uintptr_t>(g.out) % 16 == 0;
    constexpr int rows = SM::output_rows, tail = T % rows ? T % rows : rows;
    if (maps.store_tma &&
        (ps::encode(maps.out, g.out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, g.n, g.m, g.n * 2ull, 64, rows,
                    CU_TENSOR_MAP_SWIZZLE_128B) != CUDA_SUCCESS ||
         ps::encode(maps.out_tail, g.out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, g.n, g.m, g.n * 2ull, 64, tail,
                    CU_TENSOR_MAP_SWIZZLE_128B) != CUDA_SUCCESS))
        return cudaErrorInvalidValue;
    auto fn = persistent_register_kernel<G, T, Panels, Integer, Paged>;
    auto rc = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(SM));
    if (rc != cudaSuccess)
        return rc;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {G, 1, 1};
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = G * std::min((g.n + G * 128 - 1) / (G * 128), 20 / G);
    cfg.blockDim = 256 + SM::decode_threads;
    cfg.dynamicSmemBytes = sizeof(SM);
    cfg.stream = stream;
    cfg.attrs = G == 2 ? &attr : nullptr;
    cfg.numAttrs = G == 2 ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, fn, maps, g);
}

enum class RegisterSchedule { Async, Prefetch, Wide, CachedActivation, MatrixStore, Rotated,
                              FixedPrefixMatrixStore, DeepPrefix, StreamK, CompactStreamK, FixedMatrix149 };

using ps::StreamKTail;

struct StreamKTail149 {
    static constexpr int full_tiles = 40, tail_tiles = 8, slices = 2;
    static constexpr int cols = 256, rows = 160, tile_elements = rows * cols;
    static constexpr int compact_parts = tail_tiles * slices;
    static constexpr uint64_t bytes = uint64_t(compact_parts) * tile_elements * sizeof(__nv_bfloat16);
    static constexpr bool supports(int m, int n, int k) {
        return m == 149 && n == (full_tiles + tail_tiles) * cols && k == 2048;
    }
};

// Each worker has already issued four complete tiles. Consecutive jobs in
// this table go to consecutive workers modulo ten. All K bounds count QG128
// groups, and each tile's two disjoint parts occupy adjacent BF16 pages.
[[maybe_unused]] __device__ __constant__ StreamKTail::Job tail149_jobs[StreamKTail149::compact_parts] = {
    {40, 14, 16,  1}, {41, 12, 16,  3}, {42, 10, 16,  5}, {43, 8, 16,  7},
    {45, 12, 16, 11}, {46,  8, 16, 13}, {40,  0, 14,  0}, {44, 4, 16,  9},
    {45,  0, 12, 10}, {47,  4, 16, 15}, {41,  0, 12,  2}, {42, 0, 10,  4},
    {43,  0,  8,  6}, {44,  0,  4,  8}, {46,  0,  8, 12}, {47, 0,  4, 14},
};

struct AsyncMaps : ps::Maps {
    CUtensorMap x_tail, sf_tail, scale, neg, plane[4];
};

struct CompactTailMaps : AsyncMaps {
    CUtensorMap partial16, partial32;
};

// Each CTA owns 128 output channels. One pass over K feeds either the
// 160-token panel or all three aligned panels of the 287-token projection.
template <int G, int M, RegisterSchedule Schedule> struct AsyncShared {
    static constexpr bool compact_tail = Schedule == RegisterSchedule::CompactStreamK;
    static constexpr bool stream_k = Schedule == RegisterSchedule::StreamK || compact_tail;
    static constexpr bool split_149 = compact_tail && M == 149;
    using Tail = std::conditional_t<split_149, StreamKTail149, StreamKTail>;
    using Map = std::conditional_t<compact_tail, CompactTailMaps, AsyncMaps>;
    static constexpr bool fixed_matrix_149 = Schedule == RegisterSchedule::FixedMatrix149;
    static constexpr bool dual_scale = G == 2 && M == 149 && (Schedule == RegisterSchedule::Rotated || fixed_matrix_149);
    static constexpr bool cache_even_scales = dual_scale || (G == 2 && M == 149 && Schedule == RegisterSchedule::Prefetch);
    static constexpr bool fixed_prefix = Schedule == RegisterSchedule::FixedPrefixMatrixStore || stream_k;
    static constexpr bool deep_prefix = Schedule == RegisterSchedule::DeepPrefix;
    static constexpr bool matrix_store = Schedule == RegisterSchedule::MatrixStore || fixed_prefix || deep_prefix || cache_even_scales;
    static constexpr bool Wide = Schedule == RegisterSchedule::Wide || (matrix_store && M == 287);
    static constexpr bool CacheX = Schedule == RegisterSchedule::CachedActivation;
    static constexpr bool rotated = Schedule == RegisterSchedule::Rotated || fixed_matrix_149 || deep_prefix;
    static constexpr bool paired_matrix_decode = G == 2 && M == 149 && (Schedule == RegisterSchedule::MatrixStore || split_149);
    enum : bool { decode_ahead = rotated || paired_matrix_decode || cache_even_scales };
    static constexpr bool prefix_tma =
        Schedule == RegisterSchedule::Prefetch || rotated || fixed_prefix || (matrix_store && M == 149);
    enum : bool { forward_decode = Wide || CacheX || deep_prefix };
    static_assert(G == 1 || G == 2);
    static_assert(M == 149 || M == 287);
    static_assert(!CacheX || (M == 149 && G == 2));
    static_assert(!deep_prefix || (M == 149 && G == 2));
    static constexpr int groups = M == 149 ? 16 : 32;
    static constexpr int tokens = M == 149 ? 160 : 288;
    static constexpr int parts = M == 149 ? 2 : 3;
    static constexpr int Q = ((prefix_tma && M == 149) || (Wide && G == 2)) ? 2 : 1;
    static constexpr int scale_width = (Q == 2 || CacheX || cache_even_scales) && M == 149 ? 16 : 32;
    static constexpr int neg_width = deep_prefix || cache_even_scales ? 16 : 32;
    static constexpr int stages = Q == 2 ? 2 : M == 149 && !CacheX ? 4 : 3;
    static constexpr int raw_slots = (Q == 2 && !deep_prefix) ? 2 : 3;
    static constexpr bool compact_prefix = matrix_store && M == 149;
    static constexpr int matrix_rows = compact_prefix && !deep_prefix ? 32 : 16;
    static constexpr int scale_warps = compact_prefix || fixed_prefix ? 2 : 4;
    static constexpr bool separate_scale_issuer = compact_prefix;
    static constexpr int scale_columns = cache_even_scales ? 8 : 8 + 8 * parts;
    static constexpr int raw_barriers = compact_prefix ? 4 * raw_slots : raw_slots;
    enum : int { max_regs = paired_matrix_decode || cache_even_scales ? 72 : 64 };
    __host__ __device__ static constexpr int raw_groups(int active) {
        if (fixed_prefix)
            return Q;
        if (compact_prefix)
            return active <= 2 ? 2 * Q : Q;
        if (prefix_tma)
            return active == 1 ? 4 * Q : active == 2 ? 2 * Q : Q;
        return Q;
    }
    static constexpr int acc_slots = M == 149 ? 2 : 5;
    static constexpr int scale_base = CacheX ? 224 + groups * 16 : M == 149 ? 320 : 448;
    static constexpr int output_rows = G == 1 && (M == 287 || Q == 2) ? 16 : 32;
    // Keep every even group's activation scales between jobs. Only the odd
    // group in a K256 stage needs a new TMEM bundle on subsequent columns.
    __device__ static constexpr int activation_scale_offset(int kg, int stage, int q) {
        constexpr int base = scale_base + stages * Q * scale_columns;
        return base + (q == 0 ? kg / 2 : groups / 2 + stage) * 8 * parts;
    }
    static_assert(!cache_even_scales || scale_base + stages * Q * scale_columns + (groups / 2 + stages) * 8 * parts == 512);
    static_assert(scale_base + (separate_scale_issuer ? stages * Q * scale_columns
                                : CacheX              ? stages * 8
                                                      : 2 * scale_columns) <=
                  512);

    struct alignas(Q == 2 ? 1024 : 512) Stage {
        uint8_t x[CacheX ? 8 : tokens / G][64 * Q], w[2][128][64 * Q];
        uint32_t sf_x[parts][Q][2][128], sf_w[Q][2][128];
    } ring[stages];
    struct alignas(512) CachedActivation {
        uint8_t rows[groups][tokens / G][64];
    };
    struct EmptyActivation {};
    std::conditional_t<CacheX, CachedActivation, EmptyActivation> activation;
    static constexpr int raw_alignment = matrix_store && M == 287 ? 1024 : 512;
    alignas(raw_alignment) uint32_t raw[raw_slots][4][16][Q][64];
    struct alignas(512) Metadata {
        half scale[128][scale_width];
        union {
            half neg[128][neg_width];
            __nv_bfloat16 beta[128][neg_width];
        };
    } meta[2];
    alignas(512) __nv_bfloat16 sums[tokens / G][32];
    alignas(1024) __nv_bfloat16 swizzled[2][2][matrix_store     ? (M == 149 ? matrix_rows : 8)
                                               : Wide || CacheX ? 1
                                                                : output_rows][64];
    uint64_t raw_full[raw_barriers], raw_free[raw_barriers];
    // At low widths a deep raw box spans two operand stages. Its release
    // cannot signal that the first stage is ready for UMMA.
    uint64_t activated[stages], decoded[deep_prefix ? stages * 2 : stages], retired[stages];
    uint64_t meta_ready[2], meta_free[2], sums_ready;
    uint64_t acc_ready[acc_slots], acc_free[acc_slots];
    uint32_t tmem;
};

#if !defined(__CUDA_ARCH__) || defined(__CUDA_ARCH_FEAT_SM110_ALL)
template <int M, bool Wide, class F> __device__ __forceinline__ void aligned_panels(F f) {
    if constexpr (M == 149) {
        f(std::integral_constant<int, 160>{}, 0);
    } else if constexpr (Wide) {
        f(std::integral_constant<int, 256>{}, 0);
        f(std::integral_constant<int, 32>{}, 2);
    } else {
        f(std::integral_constant<int, 128>{}, 0);
        f(std::integral_constant<int, 128>{}, 1);
        f(std::integral_constant<int, 32>{}, 2);
    }
}

struct PanelSlot {
    int id, epoch, offset;
};

template <int M, bool Wide, bool CacheX> __device__ __forceinline__ PanelSlot panel_slot(int seq, int panel) {
    if constexpr (M == 149)
        return {seq & 1, seq / 2, (seq & 1) * (CacheX ? 64 : 160)};
    if (panel == 2)
        return {3 + (seq & 1), seq / 2, 384 + (seq & 1) * 32};
    if constexpr (Wide)
        return {seq & 1, seq / 2, (seq & 1) * 128};
    int ordinal = seq * 2 + panel, id = ordinal % 3;
    return {id, ordinal / 3, id * 128};
}

template <int G, int M, RegisterSchedule Schedule>
__device__ __forceinline__ void cache_sums(const MsGemm &g, AsyncShared<G, M, Schedule> &sh, int rank) {
    constexpr int groups = AsyncShared<G, M, Schedule>::groups;
    constexpr bool Wide = AsyncShared<G, M, Schedule>::Wide;
    aligned_panels<M, Wide>([&](auto width, int panel) {
        constexpr int rows = decltype(width)::value / G;
        int base = panel * 128;
        for (int i = threadIdx.x & 31; i < rows * (groups / 4); i += 32) {
            int r = i / (groups / 4), j = i % (groups / 4) * 4;
            int row = base + rank * rows + r;
            float4 v{};
            if (row < M) {
                const float *src = g.fp4_group_sums + row * groups + j;
                if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0)
                    v = *reinterpret_cast<const float4 *>(src);
                else
                    v = make_float4(src[0], src[1], src[2], src[3]);
            }
            auto lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
            auto *dst = sh.sums[base / G + r] + (j ^ ((r & 6) * 4));
            *reinterpret_cast<uint2 *>(dst) =
                make_uint2(*reinterpret_cast<unsigned *>(&lo), *reinterpret_cast<unsigned *>(&hi));
        }
    });
    tma_fence_async_shared();
    warp_arrive<G>(&sh.sums_ready);
}

// The plain epilogue transposes an 8x8 warp fragment in registers. Each
// 16B global store spans contiguous output channels; no shared-memory
// staging remains live across an accumulator handoff.
template <int G, int T>
__device__ __forceinline__ void store_vector_panel(const MsGemm &g, int n0, int m0, int ep, uint32_t d,
                                                   uint64_t *release) {
    for (int j = 0; j < T; j += 16) {
        uint32_t v[16];
        const uint32_t addr = d + j + ((ep & 96) << 16);
        cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b16x::copy(addr, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7],
                                                                  v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]);
        tcgen05_wait_ld();
        if (release && j + 16 == T) {
            tcgen05_fence_before_thread_sync();
            asm volatile("bar.sync 1,128;" ::: "memory");
            if (ep == 0)
                ps::cluster_arrive<G>(release);
        }
#pragma unroll
        for (int h = 0; h < 16; h += 8) {
            int row = m0 + j + h + (ep & 7), col = n0 + (ep & ~7);
            uint4 packed = transpose_bf16(v + h, ep);
            if (row < g.m && col < g.n)
                *reinterpret_cast<uint4 *>(static_cast<__nv_bfloat16 *>(g.out) + size_t(row) * g.n + col) = packed;
        }
    }
}

// A 16x256b TMEM load returns consecutive token pairs for each of two
// channel rows per lane. Those pairs are the source registers of STSM.T;
// two TMEM half-warp tiles supply all four 8x8 matrices of one PTX store.
template <int P, int G, int T, class SM>
__device__ __forceinline__ void store_matrix_panel(const MsGemm &g, const AsyncMaps &maps, SM &sh, int n0, int m0,
                                                   int ep, uint32_t d, uint64_t *release, int &stores,
                                                   const CUtensorMap *partial_map = nullptr) {
    using Load = cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_16dp256b2x;
    constexpr bool raw_pages = SM::tokens == 288 && P < 4;
    constexpr int rows = raw_pages ? 32 : SM::matrix_rows, pages = SM::tokens == 160 || raw_pages ? 2 : 1;
    static_assert(T % rows == 0);
    auto *base = reinterpret_cast<__nv_bfloat16 *>(sh.swizzled);
    auto *second = base;
    if constexpr (raw_pages) {
        // Each unused fourth-plane slot is exactly one 32x128 output page.
        // At W8 all planes belong to TMA; the shorter dedicated page is live.
        static_assert(!SM::compact_prefix && SM::raw_groups(P) == SM::Q && SM::raw_slots == 2 &&
                      sizeof(sh.raw[0][3]) == rows * 128 * 2);
        base = reinterpret_cast<__nv_bfloat16 *>(sh.raw[0][3]);
        second = reinterpret_cast<__nv_bfloat16 *>(sh.raw[1][3]);
    } else if constexpr (pages == 2) {
        second = base + rows * 128;
    }
    const auto *out = partial_map ? partial_map : (raw_pages ? &maps.out_tail : &maps.out);
    bool swizzle = g.n % 64 == 0;
    for (int j = 0; j < T; j += rows, ++stores) {
        auto *tile = pages == 2 && (stores & 1) ? second : base;
#pragma unroll
        for (int offset = 0; offset < rows; offset += 16) {
            uint32_t v[2][8];
#pragma unroll
            for (int z = 0; z < 2; ++z) {
                uint32_t addr = d + j + offset + (((ep & 96) + z * 16) << 16);
                Load::copy(addr, v[z][0], v[z][1], v[z][2], v[z][3], v[z][4], v[z][5], v[z][6], v[z][7]);
            }
            tcgen05_wait_ld();
            if (release && j + offset + 16 == T) {
                tcgen05_fence_before_thread_sync();
                asm volatile("bar.sync 1,128;" ::: "memory");
                if (ep == 0)
                    ps::cluster_arrive<G>(release);
            }
            if (offset == 0) {
                if (stores >= pages && ep == 0)
                    tma_wait_store_group<pages - 1, true>();
                asm volatile("bar.sync 1,128;" ::: "memory");
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t packed[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const auto *pair = &v[r / 2][h * 4 + (r % 2) * 2];
                    auto bf = __floats2bfloat162_rn(__uint_as_float(pair[0]), __uint_as_float(pair[1]));
                    packed[r] = *reinterpret_cast<const uint32_t *>(&bf);
                }
                int lane = ep & 31, row = offset + h * 8 + (lane & 7), col = (ep & 96) + (lane / 8) * 8;
                int dest = row * 128 + col;
                if (swizzle)
                    dest ^= ((2 * row + col / 64) & 7) * 8;
                st_shared<4, true>(smem(tile + dest), packed);
            }
        }
        tma_fence_async_shared();
        asm volatile("bar.sync 1,128;" ::: "memory");
        if (ep == 0) {
            if constexpr (SM::paired_matrix_decode) {
                // The output will feed the next projection or the same-stream
                // partial reducer. Retain it in L2 as weights stream past.
                uint64_t policy;
                asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
                if (swizzle)
                    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group.L2::cache_hint"
                                 " [%0, {%1,%2,%3}], [%4], %5;" :: "l"(out), "r"(0), "r"(n0 / 64), "r"(m0 + j),
                                 "r"(smem(tile)), "l"(policy) : "memory");
                else
                    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group.L2::cache_hint"
                                 " [%0, {%1,%2}], [%3], %4;" :: "l"(out), "r"(n0), "r"(m0 + j), "r"(smem(tile)),
                                 "l"(policy) : "memory");
            } else if (swizzle)
                tma_store_3d(tile, out, 0, n0 / 64, m0 + j);
            else
                tma_store_2d(tile, out, n0, m0 + j);
            tma_commit_store_group();
        }
    }
}

template <int G, int T>
__device__ __forceinline__ void store_partial_panel(float *dst, int m0, int ep, uint32_t d, uint64_t *release) {
    // TMEM lanes are consecutive channels. Keeping the padded token row
    // gives every warp coalesced stores, including the final 32-token panel.
    for (int j = 0; j < T; j += 8) {
        uint32_t v[8];
        tcgen05_ld_32x32b_x8(d + j + ((ep & 96) << 16), v);
        tcgen05_wait_ld();
        if (release && j + 8 == T) {
            tcgen05_fence_before_thread_sync();
            asm volatile("bar.sync 1,128;" ::: "memory");
            if (ep == 0)
                ps::cluster_arrive<G>(release);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
            dst[(m0 + j + i) * StreamKTail::cols + ep] = __uint_as_float(v[i]);
    }
}

enum class AsyncRole { General, LoadW, LoadX, IssueMma, Metadata, Epilogue, Decode, Scale, CopyWScale, CopyXScale };

template <int P, AsyncRole Worker, int G, int M, RegisterSchedule Schedule>
__device__ void async_work(const MsGemm &g, const typename AsyncShared<G, M, Schedule>::Map &maps,
                           AsyncShared<G, M, Schedule> &sh) {
    using SM = AsyncShared<G, M, Schedule>;
    constexpr bool Wide = SM::Wide, CacheX = SM::CacheX;
    constexpr int groups = SM::groups, stages = SM::stages, Q = SM::Q;
    // Each raw slot can hold four planes at Q consecutive K groups.
    // Narrow routes fill that same physical slot by fetching a longer K run.
    constexpr int raw_q = SM::raw_groups(P);
    // M149 packs slots to their active-prefix byte size. More slots fit at
    // narrower widths; slot lifetime still ends at its last decoded K group.
    constexpr int slot_groups = SM::compact_prefix ? P * raw_q : 4 * Q;
    constexpr int raw_slots = SM::raw_slots * 4 * Q / slot_groups;
    static_assert(P * raw_q <= 4 * Q && groups % raw_q == 0);
    constexpr int terms = P == 1 ? 1 : 2;
    const int tid = threadIdx.x, role = tid / 32, rank = blockIdx.x % G;
    constexpr bool fixed = Worker != AsyncRole::General;
    static_assert(!fixed || ((groups / Q) % (2 * stages) == 0 && (groups / raw_q) % raw_slots == 0));
    const bool produces_scales = fixed ? Worker == AsyncRole::Scale : role >= 24 && role < 24 + SM::scale_warps;
    const bool copy_w = fixed ? Worker == AsyncRole::CopyWScale : tid == (24 + SM::scale_warps) * 32;
    const bool copy_x = fixed ? Worker == AsyncRole::CopyXScale : SM::dual_scale && tid == 27 * 32;
    using Tail = typename SM::Tail;
    constexpr int parts = SM::compact_tail ? Tail::compact_parts : Tail::tail_tiles * Tail::slices;
    const int nc = fixed ? 48 : SM::stream_k ? Tail::full_tiles + parts : (g.n + 128 * G - 1) / (128 * G);
    const int workers = fixed ? 10 : gridDim.x / G;
    int iter = 0, seq = 0, stores = 0;
    constexpr float center = P == 1 ? 2.f : P == 2 ? 2.125f : P == 3 ? 2.03125f : 2.25f;
    for (int job = blockIdx.x / G; job < nc; job += workers, ++seq) {
        StreamKTail::Job tile{job, 0, groups, -1};
        if constexpr (SM::split_149) {
            // Stagger the short jobs between complete tiles. The last three
            // columns then overlap their epilogues with a full K loop.
            int worker = blockIdx.x / G, part_jobs = 1 + (worker < 6);
            if (seq && seq <= part_jobs)
                tile = tail149_jobs[worker + (seq - 1) * 10];
            else if (seq)
                tile.col = job - part_jobs * 10;
        } else if constexpr (SM::stream_k)
            tile = StreamKTail::job<SM::compact_tail>(job);
        const int col = tile.col, first = tile.first, end = tile.end;
        const bool partial = tile.part >= 0;
        int n0 = (col * G + rank) * 128, mb = seq & 1;
        auto &meta = sh.meta[mb];
        if (fixed ? Worker == AsyncRole::Epilogue : role >= 4 && role < 8) {
            aligned_panels<M, Wide>([&](auto width, int panel) {
                [[maybe_unused]] constexpr int T = decltype(width)::value;
                auto slot = panel_slot<M, Wide, CacheX>(seq, panel);
                Bar::wait(&sh.acc_ready[slot.id], slot.epoch & 1);
                tcgen05_fence_after_thread_sync();
                if constexpr (Wide || CacheX || SM::matrix_store) {
                    auto drain = [&](auto width, int offset, uint64_t *release) {
                        constexpr int cols = decltype(width)::value;
                        int m0 = panel * 128 + offset;
                        uint32_t src = sh.tmem + slot.offset + offset;
                        if (partial) {
                            if constexpr (SM::compact_tail) {
                                const auto *map = SM::split_149 || P < 4 ? &maps.partial32 : &maps.partial16;
                                store_matrix_panel<P, G, cols>(g, maps, sh, rank * 128, Tail::rows * tile.part + m0,
                                                               tid - 128, src, release, stores, map);
                            } else {
                                auto *dst = static_cast<float *>(g.workspace) + tile.part * StreamKTail::tile_elements + rank * 128;
                                store_partial_panel<G, cols>(dst, m0, tid - 128, src, release);
                            }
                            return;
                        }
                        if (maps.store_tma) {
                            if constexpr (SM::matrix_store)
                                store_matrix_panel<P, G, cols>(g, maps, sh, n0, m0, tid - 128, src, release, stores);
                            else
                                store_vector_panel<G, cols>(g, n0, m0, tid - 128, src, release);
                        } else
                            store_fused_panel<G, cols>(g, n0, m0, tid - 128, src, release);
                    };
                    if constexpr (CacheX) {
                        // The adjacent 160-column accumulators intersect on
                        // physical columns [64,160). Drain those 96 columns
                        // before handing the intersection back to the issuer.
                        int overlap = seq & 1 ? 0 : 64;
                        drain(std::integral_constant<int, 96>{}, overlap, &sh.acc_free[slot.id]);
                        drain(std::integral_constant<int, 64>{}, seq & 1 ? 96 : 0, nullptr);
                    } else if constexpr (T == 256) {
                        // The adjacent 256-column windows intersect at physical
                        // columns [128,256). Release those before draining the
                        // disjoint half, which stays live until seq+2.
                        int overlap = seq & 1 ? 0 : 128;
                        drain(std::integral_constant<int, 128>{}, overlap, &sh.acc_free[slot.id]);
                        drain(std::integral_constant<int, 128>{}, 128 - overlap, nullptr);
                    } else
                        drain(width, 0, &sh.acc_free[slot.id]);
                } else if (maps.store_tma)
                    store_plain_panel<G, T>(maps, sh, n0, panel * 128, tid - 128, stores, sh.tmem + slot.offset,
                                            &sh.acc_free[slot.id]);
                else
                    store_fused_panel<G, T>(g, n0, panel * 128, tid - 128, sh.tmem + slot.offset,
                                            &sh.acc_free[slot.id]);
            });
            continue;
        }
        // The metadata producer may run a column ahead. Only the issuer
        // releases this storage, after the final affine correction consumed it.
        if ((!fixed || Worker == AsyncRole::Metadata) && tid == 96) {
            if (seq >= 2)
                Bar::wait(&sh.meta_free[mb], ((seq - 2) / 2) & 1);
            Tx::arrive_and_expect_tx(&sh.meta_ready[mb], sizeof(meta));
            tma_load_2d(&maps.scale, meta.scale, &sh.meta_ready[mb], 0, n0);
            tma_load_2d(&maps.neg, meta.neg, &sh.meta_ready[mb], 0, n0);
        }
        if (fixed ? Worker == AsyncRole::Metadata : role == 3) {
            if (seq == 0)
                cache_sums(g, sh, rank);
            if constexpr (SM::deep_prefix) {
                // This warp owns the two metadata slots, so it can fill L2
                // for the next column while the ring consumes the current one.
                // Every request ends at the device route's last active plane.
                if (tid == 96)
                    for (int kg = 0; kg < groups; kg += raw_q)
                        tma_prefetch_4d(&maps.plane[P - 1], 0, kg * 2, n0 / 8, 0);
            }
            continue;
        }
        if (produces_scales)
            Bar::wait(&sh.meta_ready[mb], (seq / 2) & 1);

        if constexpr (SM::stream_k) {
            // The final slice corrects the complete dot product. Populate its
            // missing beta entries before its first stage is published.
            if (partial && end == groups && produces_scales) {
                for (int r = tid - 24 * 32; r < 128; r += SM::scale_warps * 32) {
                    for (int kg = 0; kg < first; ++kg) {
                        const int j = kg ^ ((r & 6) * 4);
                        const int sj = SM::scale_width == 16 ? kg ^ ((r & 4) * 2) : j;
                        meta.beta[r][j] = __float2bfloat16_rn(fmaf(center, float(meta.scale[r][sj]), float(meta.neg[r][j])));
                    }
                }
            }
        }
        // Eight K256 stages per full M149 tile are an integer number of
        // operand-ring epochs. The specialized workers reuse those offsets
        // directly, including across successive columns in the same CTA.
        constexpr int Unroll = fixed ? 4 : 1;
#pragma unroll Unroll
        for (int kg = first; kg < end; kg += Q, ++iter) {
            const int ring_iter = fixed ? kg / Q : iter;
            int s = ring_iter % stages, phase = (ring_iter / stages) & 1;
            // The paired CTAs use the same physical K chunk. Ring epochs
            // and the initialize/accumulate predicate follow logical K.
            const int physical_kg = SM::rotated ? (kg + (col % (groups / raw_q)) * raw_q) % groups : kg;
            const int chunk = iter / (raw_q / Q), within = kg % raw_q;
            const int raw = (fixed ? kg / raw_q : chunk) % raw_slots, raw_phase = (chunk / raw_slots) & 1;
            auto *raw_base = reinterpret_cast<uint32_t *>(sh.raw) + raw * slot_groups * 16 * 64;
            auto &st = sh.ring[s];
            if (fixed ? Worker == AsyncRole::LoadW : tid == 0) {
                if (within)
                    continue;
                if (chunk >= raw_slots)
                    Bar::wait(&sh.raw_free[raw], raw_phase ^ 1);
                Tx::arrive_and_expect_tx(&sh.raw_full[raw], P * raw_q * 16 * 64 * sizeof(uint32_t));
                if constexpr (SM::split_149 && P > 2) {
                    // The high-width slice spans distant plane bases. Give
                    // each one an independent TMA request and a common epoch.
#pragma unroll
                    for (int p = 0; p < P; ++p)
                        tma_load_4d<1, true>(&maps.plane[P - 1], raw_base + p * raw_q * 16 * 64,
                                             &sh.raw_full[raw], 0, physical_kg * 2, n0 / 8, p);
                } else if constexpr (SM::prefix_tma) {
                    tma_load_4d<1, !SM::deep_prefix>(&maps.plane[P - 1], raw_base, &sh.raw_full[raw], 0, physical_kg * 2,
                                                     n0 / 8, 0);
                } else {
#pragma unroll
                    for (int p = 0; p < P; ++p)
                        tma_load_3d<1, Wide>(&maps.plane[p], sh.raw[raw][p], &sh.raw_full[raw], 0, kg * 2, n0 / 8);
                }
            } else if (fixed ? Worker == AsyncRole::LoadX : tid == 32) {
                if constexpr (CacheX)
                    if (seq)
                        continue;
                if (iter >= stages)
                    Bar::wait(&sh.retired[s], phase ^ 1);
                if (rank == 0) {
                    int scale_bytes = SM::cache_even_scales && seq ? sizeof(st.sf_x) / 2 : sizeof(st.sf_x);
                    Tx::arrive_and_expect_tx(&sh.activated[s], G * (SM::tokens / G * (64 * Q) + scale_bytes));
                }
                aligned_panels<M, Wide>([&](auto width, int panel) {
                    constexpr int T = decltype(width)::value;
                    const int base = panel * 128;
                    void *target = st.x[base / G];
                    if constexpr (CacheX)
                        target = sh.activation.rows[kg][0];
                    tma_load_2d<1, false, G>(T == 32 ? &maps.x_tail : &maps.x, target, &sh.activated[s],
                                             physical_kg * 64, base + rank * (T / G));
                    bool odd_only = SM::cache_even_scales && seq;
                    tma_load_2d<1, false, G>(odd_only || (Wide && T == 32) ? &maps.sf_tail : &maps.sf, st.sf_x[panel],
                                             &sh.activated[s], (physical_kg + int(odd_only)) * 128, panel);
                });
            } else if ((fixed || (SM::separate_scale_issuer && rank == 0)) && (copy_w || copy_x)) {
                // Both CTAs have published their E4M3 weight scales and the
                // activation TMA has filled this stage. Different stages and
                // QG128 groups have disjoint TMEM scale columns.
                Bar::wait(&sh.activated[s], phase);
                tcgen05_fence_after_thread_sync();
#pragma unroll
                for (int q = 0; q < Q; ++q) {
                    const uint32_t sf = sh.tmem + SM::scale_base + (s * Q + q) * SM::scale_columns;
#pragma unroll
                    for (int t = 0; t < terms; ++t)
                        if (!SM::dual_scale || copy_w)
                            tcgen05_cp_scale<G>(sf + t * 4, st.sf_w[q][t]);
                    if constexpr (!SM::dual_scale || Worker != AsyncRole::CopyWScale) {
                        if ((SM::dual_scale && copy_w) || (SM::cache_even_scales && q == 0 && seq))
                            continue;
#pragma unroll
                        for (int h = 0; h < 2; ++h)
#pragma unroll
                            for (int part = 0; part < SM::parts; ++part) {
                                uint32_t xsf = SM::cache_even_scales ? sh.tmem + SM::activation_scale_offset(physical_kg, s, q) : sf + 8;
                                auto *source = SM::cache_even_scales && seq ? st.sf_x[0][part][h] : st.sf_x[part][q][h];
                                tcgen05_cp_scale<G>(xsf + (h * SM::parts + part) * 4, source);
                            }
                    }
                }
                // Signal only CTA 0, where the cooperating MMA is issued.
                asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.multicast::cluster.b64 [%0],%1;" ::"r"(
                                 smem(&sh.decoded[s])),
                             "h"(uint16_t(1))
                             : "memory");
            } else if (fixed ? Worker == AsyncRole::IssueMma : tid == 64 && rank == 0) {
                if (kg == first) {
                    aligned_panels<M, Wide>([&](auto width, int panel) {
                        auto slot = panel_slot<M, Wide, CacheX>(seq, panel);
                        if constexpr (CacheX || (Wide && decltype(width)::value == 256)) {
                            if (seq)
                                Bar::wait(&sh.acc_free[(seq - 1) & 1], ((seq - 1) / 2) & 1);
                        } else if (slot.epoch)
                            Bar::wait(&sh.acc_free[slot.id], (slot.epoch - 1) & 1);
                    });
                }
                if (!SM::separate_scale_issuer && (!CacheX || seq == 0))
                    Bar::wait(&sh.activated[s], phase);
                Bar::wait(&sh.decoded[s], phase);
                tcgen05_fence_after_thread_sync();
                // An in-warp upload uses two alternating scale bundles; the
                // independent issuer has already completed this stage's copies.
                const auto operand = tcgen05_smem_desc<64 * Q>(&st);
#pragma unroll
                for (int q = 0; q < Q; ++q) {
                    const uint32_t sf = sh.tmem + SM::scale_base +
                                        (SM::separate_scale_issuer ? (s * Q + q) * SM::scale_columns
                                         : CacheX                  ? s * 8
                                                                   : ((iter * Q + q) & 1) * SM::scale_columns);
                    if constexpr (!SM::separate_scale_issuer) {
#pragma unroll
                        for (int t = 0; t < terms; ++t)
                            tcgen05_cp_scale<G>(sf + t * 4, st.sf_w[q][t]);
                    }
                    aligned_panels<M, Wide>([&](auto width, int panel) {
                        constexpr int T = decltype(width)::value, parts = (T + 127) / 128;
                        auto slot = panel_slot<M, Wide, CacheX>(seq, panel);
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            uint32_t xsf =
                                CacheX ? sh.tmem + 224 + kg * 16 + h * 8 : sf + 8 + panel * 8 + h * 4 * parts;
                            if constexpr (SM::cache_even_scales)
                                xsf = sh.tmem + SM::activation_scale_offset(physical_kg, s, q) + h * 4 * parts;
                            if (!SM::separate_scale_issuer && (!CacheX || seq == 0)) {
#pragma unroll
                                for (int part = 0; part < parts; ++part)
                                    tcgen05_cp_scale<G>(xsf + 4 * part, st.sf_x[panel + part][q][h]);
                            }
                            uint64_t xdesc = operand + (panel * 128 / G * (64 * Q) + q * 64 + h * 32) / 16;
                            if constexpr (CacheX)
                                xdesc = tcgen05_smem_desc<64>(sh.activation.rows[kg][0] + h * 32);
#pragma unroll
                            for (int t = 0; t < terms; ++t)
                                tcgen05_mma_mxf4nvf4<T, 16, true, G, (P > 1)>(
                                    sh.tmem + slot.offset,
                                    operand + (sizeof(st.x) + t * sizeof(st.w[0]) + q * 64 + h * 32) / 16, xdesc,
                                    sf + 4 * t, xsf, 0, kg != first || q || h || t);
                        }
                    });
                }
                commit<G>(&sh.retired[s]);
                if (kg + Q == end) {
                    if (seq == 0)
                        Bar::wait(&sh.sums_ready, 0);
                    tcgen05_fence_after_thread_sync();
                    aligned_panels<M, Wide>([&](auto width, int panel) {
                        constexpr int T = decltype(width)::value;
                        auto slot = panel_slot<M, Wide, CacheX>(seq, panel);
#pragma unroll
                        for (int j = 0; j < groups; j += 16)
                            if (end == groups)
                            correct<G, T>(sh.tmem + slot.offset, tcgen05_smem_desc<2 * SM::neg_width>(meta.beta[0] + j),
                                              tcgen05_smem_desc<64>(sh.sums[panel * 128 / G] + j));
                        commit<G>(&sh.acc_ready[slot.id]);
                    });
                    // The producer waits only when this metadata slot is
                    // reused two jobs later. At shutdown the final acc_ready
                    // must be the last asynchronous multicast.
                    if (job + 2 * workers < nc)
                        commit<G>(&sh.meta_free[mb]);
                }
            } else if (fixed ? Worker == AsyncRole::Decode : role >= 8 && role < 24) {
                if constexpr (!SM::decode_ahead)
                    if (iter >= stages)
                        Bar::wait(&sh.retired[s], phase ^ 1);
                if (within == 0)
                    Bar::wait(&sh.raw_full[raw], raw_phase);
                int tile = role - 8, stripe = tile * raw_q + within;
                auto *src = raw_base + stripe * 64;
                auto unpack = [&](int q) {
                    return fp::unpack_values<P, true, true, true, true>(src + q * 64, 16 * raw_q * 64, true, {},
                                                                        stripe + q);
                };
                auto write = [&](int q, fp::PackedTerms values) {
                    if constexpr (Q == 1) {
                        fp::store_packed<P>(st, tile, values);
                    } else {
                        int lane = tid & 31, row = tile * 8 + (lane & 3) * 2 + ((lane >> 2) & 1);
                        int byte = (q * 64 + (lane >> 3) * 16) ^ ((row & 7) * 16);
                        *reinterpret_cast<uint4 *>(st.w[0][row] + byte) = values.hi;
                        if constexpr (P > 1)
                            *reinterpret_cast<uint4 *>(st.w[1][row] + byte) = values.lo;
                    }
                };
                if constexpr (SM::decode_ahead) {
                    // Read ahead of UMMA retirement. Publishing the operand
                    // also orders every source load before raw-slot reuse.
                    fp::PackedTerms pending[Q];
#pragma unroll
                    for (int q = 0; q < Q; ++q)
                        pending[q] = unpack(q);
                    if (iter >= stages)
                        Bar::wait(&sh.retired[s], phase ^ 1);
#pragma unroll
                    for (int q = 0; q < Q; ++q)
                        write(q, pending[q]);
                } else {
#pragma unroll
                    for (int q = 0; q < Q; ++q)
                        write(q, unpack(q));
                }
                tma_fence_async_shared();
                if (within + Q == raw_q)
                    warp_arrive<1>(&sh.raw_free[raw]);
                if constexpr (SM::deep_prefix && raw_q > Q)
                    warp_arrive<1>(&sh.decoded[stages + s]);
                if constexpr (SM::dual_scale) {
                    // Join the sixteen local decode warps before notifying
                    // the peer CTA. Each cluster contributes two arrivals.
                    asm volatile("bar.sync 3, 512;" ::: "memory");
                    if (tid == 8 * 32)
                        ps::cluster_arrive<G>(&sh.decoded[s]);
                } else if constexpr (!SM::forward_decode)
                    warp_arrive<G>(&sh.decoded[s]);
            } else if (produces_scales) {
                if (iter >= stages)
                    Bar::wait(&sh.retired[s], phase ^ 1);
#pragma unroll
                for (int q = 0; q < Q; ++q) {
#pragma unroll
                    for (int r = tid - 24 * 32; r < 128; r += SM::scale_warps * 32) {
                        int j = (physical_kg + q) ^ (SM::neg_width == 16 ? (r & 4) * 2 : (r & 6) * 4);
                        float scale =
                                  float(meta.scale[r][SM::scale_width == 16 ? (physical_kg + q) ^ ((r & 4) * 2) : j]),
                              neg = float(meta.neg[r][j]);
                        constexpr float high = P == 1 ? 1.f : .5f;
                        constexpr float low = P == 2 ? .25f : P == 4 ? fp::w8_low_scale : .0625f;
                        int code = (r % 32) * 4 + r / 32;
                        if constexpr (SM::compact_prefix && P > 1) {
                            unsigned short pair;
                            asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;"
                                : "=h"(pair)
                                : "f"(scale * high), "f"(scale * low));
                            st.sf_w[q][0][code] = (pair & 255u) * 0x01010101u;
                            st.sf_w[q][1][code] = (pair >> 8) * 0x01010101u;
                        } else {
                            st.sf_w[q][0][code] = __nv_fp8_e4m3(scale * high).__x * 0x01010101u;
                            if constexpr (P > 1)
                                st.sf_w[q][1][code] = __nv_fp8_e4m3(scale * low).__x * 0x01010101u;
                        }
                        meta.beta[r][j] = __float2bfloat16_rn(fmaf(center, scale, neg));
                    }
                }
                // Forward the local 16-warp decode completion once per CTA.
                // Retirement prevents the raw-free barrier wrapping before
                // this wait even when the TMA producer has run a stage ahead.
                if constexpr (SM::forward_decode && !SM::deep_prefix)
                    if (role == 24)
                        Bar::wait(&sh.raw_free[raw], raw_phase);
                tma_fence_async_shared();
                if constexpr (SM::separate_scale_issuer)
                    warp_arrive<G>(&sh.activated[s]);
                else
                    warp_arrive<G>(&sh.decoded[s]);
                if constexpr (SM::deep_prefix) {
                    if (role == 24) {
                        if constexpr (raw_q == Q)
                            Bar::wait(&sh.raw_free[raw], raw_phase);
                        else
                            Bar::wait(&sh.decoded[stages + s], phase);
                        warp_arrive<G>(&sh.decoded[s]);
                    }
                }
            }
        }
    }
    if ((SM::matrix_store || (!Wide && !CacheX)) && tid == 128 && (maps.store_tma || SM::compact_tail))
        tma_wait_store_group<0>();
}

template <int P, int G, int M, RegisterSchedule Schedule>
__device__ __forceinline__ void dispatch_async_work(const MsGemm &g, const typename AsyncShared<G, M, Schedule>::Map &maps,
                                                    AsyncShared<G, M, Schedule> &sh) {
    if constexpr (!AsyncShared<G, M, Schedule>::fixed_matrix_149) {
        async_work<P, AsyncRole::General>(g, maps, sh);
    } else {
        // Each warp executes just its own K loop. The lone issuing lanes in
        // the even CTA drive both CTAs' TMEM and scale instructions.
        const int tid = threadIdx.x, warp = tid / 32;
        const bool primary = blockIdx.x % G == 0;
        if (warp == 3)
            async_work<P, AsyncRole::Metadata>(g, maps, sh);
        else if (warp >= 4 && warp < 8)
            async_work<P, AsyncRole::Epilogue>(g, maps, sh);
        else if (warp >= 8 && warp < 24)
            async_work<P, AsyncRole::Decode>(g, maps, sh);
        else if (warp == 24 || warp == 25)
            async_work<P, AsyncRole::Scale>(g, maps, sh);
        else if (tid == 0)
            async_work<P, AsyncRole::LoadW>(g, maps, sh);
        else if (tid == 32)
            async_work<P, AsyncRole::LoadX>(g, maps, sh);
        else if (tid == 64 && primary)
            async_work<P, AsyncRole::IssueMma>(g, maps, sh);
        else if (tid == 26 * 32 && primary)
            async_work<P, AsyncRole::CopyWScale>(g, maps, sh);
        else if (tid == 27 * 32 && primary)
            async_work<P, AsyncRole::CopyXScale>(g, maps, sh);
    }
}
#endif

template <int G, int M, RegisterSchedule Schedule, int MaxRegs = AsyncShared<G, M, Schedule>::max_regs>
__global__ __maxnreg__(MaxRegs) void async_register_kernel(const __grid_constant__ typename AsyncShared<G, M, Schedule>::Map maps,
                                                      MsGemm g) {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM110_ALL)
    __trap();
#else
    using SM = AsyncShared<G, M, Schedule>;
    extern __shared__ __align__(1024) unsigned char storage[];
    auto &sh = *reinterpret_cast<SM *>(storage);
    const int tid = threadIdx.x;
    if (tid < SM::raw_barriers) {
        Bar::init(&sh.raw_full[tid], 1);
        Bar::init(&sh.raw_free[tid], 16);
    }
    if (tid < SM::stages) {
        Bar::init(&sh.activated[tid], 1 + (SM::separate_scale_issuer ? G * SM::scale_warps : 0));
        Bar::init(&sh.decoded[tid], SM::dual_scale ? G + 2 : SM::separate_scale_issuer ? (SM::deep_prefix ? 1 : 16) * G + 1
                                          : (SM::scale_warps + (SM::forward_decode ? 0 : 16)) * G);
        if constexpr (SM::deep_prefix)
            Bar::init(&sh.decoded[SM::stages + tid], 16);
        Bar::init(&sh.retired[tid], 1);
    }
    if (tid < SM::acc_slots) {
        Bar::init(&sh.acc_ready[tid], 1);
        Bar::init(&sh.acc_free[tid], G);
    }
    if (tid < 2) {
        Bar::init(&sh.meta_ready[tid], 1);
        Bar::init(&sh.meta_free[tid], 1);
    }
    if (tid == 0)
        Bar::init(&sh.sums_ready, G);
    if (tid < 32)
        tcgen05_alloc<512, G>(smem(&sh.tmem));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    synchronize<G>();
    switch (*g.route >> 1) {
    case 1:
        dispatch_async_work<1>(g, maps, sh);
        break;
    case 2:
        dispatch_async_work<2>(g, maps, sh);
        break;
    case 3:
        dispatch_async_work<3>(g, maps, sh);
        break;
    default:
        dispatch_async_work<4>(g, maps, sh);
    }
    tcgen05_fence_before_thread_sync();
    synchronize<G>();
    if (tid < 32)
        tcgen05_dealloc<512, G>(sh.tmem);
#endif
}

template <int G, int M, RegisterSchedule Schedule = RegisterSchedule::Async>
int launch_async(const MsGemm &g, cudaStream_t stream) {
    using SM = AsyncShared<G, M, Schedule>;
    static_assert(sizeof(SM) <= 227 * 1024, "SM110a per-block shared memory limit");
    constexpr bool Wide = SM::Wide, CacheX = SM::CacheX;
    constexpr int groups = SM::groups, wide = M == 149 ? 160 : Wide ? 256 : 128, Q = SM::Q;
    constexpr auto activation_promotion = SM::deep_prefix ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B
                                                         : CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
    typename SM::Map maps{};
    auto encode_x = [&](CUtensorMap &map, int tile) {
        return ps::encode(map, g.fp4, CU_TENSOR_MAP_DATA_TYPE_UINT8, groups * 64, M, groups * 64, 64 * Q, tile / G,
                          Q == 2 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B, activation_promotion);
    };
    if (encode_x(maps.x, wide) != CUDA_SUCCESS || (M == 287 && encode_x(maps.x_tail, 32) != CUDA_SUCCESS) ||
        ps::encode(maps.sf, g.sfa, CU_TENSOR_MAP_DATA_TYPE_UINT64, groups * 128, (M + 127) / 128, groups * 1024,
                   128 * Q, (wide + 127) / 128, CU_TENSOR_MAP_SWIZZLE_NONE, activation_promotion) != CUDA_SUCCESS ||
        ((Wide || SM::cache_even_scales) &&
         ps::encode(maps.sf_tail, g.sfa, CU_TENSOR_MAP_DATA_TYPE_UINT64, groups * 128, (M + 127) / 128,
                    groups * 1024, SM::cache_even_scales ? 128 : 128 * Q, SM::cache_even_scales ? SM::parts : 1)
                    != CUDA_SUCCESS) ||
        ps::encode(maps.scale, g.scales, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, groups, g.n, groups * 2, SM::scale_width, 128,
                   SM::scale_width == 16 ? CU_TENSOR_MAP_SWIZZLE_32B : CU_TENSOR_MAP_SWIZZLE_64B) != CUDA_SUCCESS ||
        ps::encode(maps.neg, g.neg_sz, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, groups, g.n, groups * 2, SM::neg_width, 128,
                   SM::neg_width == 16 ? CU_TENSOR_MAP_SWIZZLE_32B : CU_TENSOR_MAP_SWIZZLE_64B) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    const int row_tiles = (g.n + 7) / 8;
    const int plane_row_tiles = (emboquant::effective_plane_rows(g.n, g.plane_rows) + 7) / 8;
    for (int p = 0; p < 4; ++p) {
        if constexpr (SM::prefix_tma) {
            // The route-specific descriptor uses the first plane as its base;
            // both the extent and the bounding box end exactly at plane P.
            int active = p + 1, raw_q = SM::raw_groups(active);
            cuuint64_t dims[]{32, groups * 2, size_t(row_tiles), static_cast<cuuint64_t>(active)};
            cuuint64_t strides[]{128, groups * 256, size_t(plane_row_tiles) * groups * 256};
            cuuint32_t box[]{32, static_cast<cuuint32_t>(2 * raw_q), 16,
                            static_cast<cuuint32_t>(SM::split_149 && active > 2 ? 1 : active)},
                step[]{1, 1, 1, 1};
            if (cuTensorMapEncodeTiled(&maps.plane[p], CU_TENSOR_MAP_DATA_TYPE_UINT32, 4, const_cast<void *>(g.planes),
                                       dims, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                       CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B,
                                       SM::deep_prefix ? CU_TENSOR_MAP_L2_PROMOTION_NONE : CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
                return cudaErrorInvalidValue;
        } else {
            auto *base = static_cast<const uint32_t *>(g.planes) + size_t(p) * plane_row_tiles * groups * 64;
            cuuint64_t dims[]{32, groups * 2, size_t(row_tiles)}, strides[]{128, groups * 256};
            cuuint32_t box[]{32, 2 * Q, 16}, step[]{1, 1, 1};
            if (cuTensorMapEncodeTiled(&maps.plane[p], CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, const_cast<uint32_t *>(base),
                                       dims, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                       CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
                return cudaErrorInvalidValue;
        }
    }
    maps.store_tma = !g.bias && !g.residual && !g.activation && reinterpret_cast<uintptr_t>(g.out) % 16 == 0;
    if constexpr (SM::matrix_store) {
        auto encode_store = [&](CUtensorMap &map, void *dst, int n, int m, unsigned rows) {
            if (n % 64)
                return ps::encode(map, dst, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, n, m, n * 2ull, 128, rows);
            cuuint64_t dims[]{64, size_t(n / 64), size_t(m)}, strides[]{128, size_t(n) * 2};
            cuuint32_t box[]{64, 2, rows}, steps[]{1, 1, 1};
            return cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, dst, dims, strides, box, steps,
                                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                          CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        };
        if (maps.store_tma && (encode_store(maps.out, g.out, g.n, M, SM::matrix_rows) != CUDA_SUCCESS ||
                               (M == 287 && encode_store(maps.out_tail, g.out, g.n, M, 32) != CUDA_SUCCESS)))
            return cudaErrorInvalidValue;
        if constexpr (SM::compact_tail) {
            using Tail = typename SM::Tail;
            constexpr int rows = Tail::rows * Tail::compact_parts;
            if ((!SM::split_149 && encode_store(maps.partial16, g.workspace, Tail::cols, rows, 16) != CUDA_SUCCESS) ||
                encode_store(maps.partial32, g.workspace, Tail::cols, rows, 32) != CUDA_SUCCESS)
                return cudaErrorInvalidValue;
        }
    }
    if (!SM::matrix_store && !Wide && !CacheX && maps.store_tma &&
        ps::encode(maps.out, g.out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, g.n, M, g.n * 2ull, 64, SM::output_rows,
                   CU_TENSOR_MAP_SWIZZLE_128B) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    auto fn = async_register_kernel<G, M, Schedule>;
    auto rc = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(SM));
    if (rc != cudaSuccess)
        return rc;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {G, 1, 1};
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = G * std::min((g.n + G * 128 - 1) / (G * 128), 20 / G);
    cfg.blockDim = (24 + SM::scale_warps + int(SM::separate_scale_issuer) + int(SM::dual_scale)) * 32;
    cfg.dynamicSmemBytes = sizeof(SM);
    cfg.stream = stream;
    cfg.attrs = G == 2 ? &attr : nullptr;
    cfg.numAttrs = G == 2 ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, fn, maps, g);
}
// A reduction block covers four rows of one tail tile. Each lane reads
// four contiguous channels per slice and accumulates in FP32.
template <bool Compact, class Tail = StreamKTail> __global__ void reduce_stream_k_tail(MsGemm g) {
    constexpr int cols = Tail::cols;
    const int tile = blockIdx.y;
    const int local = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const int row = local / cols;
    if (row >= g.m)
        return;
    float values[4]{};
    if constexpr (Compact) {
        struct alignas(8) Four { __nv_bfloat16 x[4]; };
        const int base = Tail::slices == 2 || tile < 4 ? tile * 2 : 8 + (tile - 4) * 3;
        const auto *parts = static_cast<const __nv_bfloat16 *>(g.workspace) + base * Tail::tile_elements + local;
#pragma unroll
        for (int slice = 0; slice < Tail::slices; ++slice) {
            if (slice == 2 && tile < 4) break;
            Four p = *reinterpret_cast<const Four *>(parts + slice * Tail::tile_elements);
#pragma unroll
            for (int i = 0; i < 4; ++i)
                values[i] += float(p.x[i]);
        }
    } else {
        const auto *parts = static_cast<const float *>(g.workspace) +
                            tile * StreamKTail::slices * StreamKTail::tile_elements + local;
#pragma unroll
        for (int slice = 0; slice < 3; ++slice) {
            auto p = *reinterpret_cast<const float4 *>(parts + slice * StreamKTail::tile_elements);
            values[0] += p.x; values[1] += p.y; values[2] += p.z; values[3] += p.w;
        }
    }
    const int col = (Tail::full_tiles + tile) * cols + local % cols;
    const int out_index = row * g.n + col;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (g.bias)
            values[i] += float(static_cast<const __nv_bfloat16 *>(g.bias)[col + i]);
        if (g.residual)
            values[i] += float(static_cast<const __nv_bfloat16 *>(g.residual)[out_index + i]);
        if (g.activation)
            values[i] = emboquant::unary_epilogue::apply(values[i], g.activation);
    }
    auto *dst = static_cast<__nv_bfloat16 *>(g.out) + out_index;
    if ((reinterpret_cast<uintptr_t>(dst) & 7) == 0) {
        auto lo = __floats2bfloat162_rn(values[0], values[1]);
        auto hi = __floats2bfloat162_rn(values[2], values[3]);
        *reinterpret_cast<uint2 *>(dst) = make_uint2(*reinterpret_cast<unsigned *>(&lo), *reinterpret_cast<unsigned *>(&hi));
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            dst[i] = __float2bfloat16_rn(values[i]);
    }
}
} // namespace

int emboquant::persistent::reduce_compact_tail(const MsGemm &g, cudaStream_t stream) {
    constexpr int threads = 256;
    const dim3 grid((g.m + 3) / 4, StreamKTail::tail_tiles);
    reduce_stream_k_tail<true><<<grid, threads, 0, stream>>>(g);
    return cudaGetLastError();
}

uint64_t ms_down_workspace(int m, int n, int k);
extern "C" uint64_t ms_stream_k_workspace(int m, int n, int k, int engine) {
    if (engine == 70) return ms_down_workspace(m,n,k);
    if (engine == 62 && StreamKTail149::supports(m, n, k))
        return StreamKTail149::bytes;
    return StreamKTail::supports(m, n, k) && (engine == 56 || engine == 59 || engine == 61)
               ? StreamKTail::workspace_bytes(engine != 56) : 0;
}

int ms_launch_persistent_register_nvfp4(const MsGemm &g, cudaStream_t stream) {
    if (!g.fp4 || !g.sfa || !g.fp4_group_sums || !g.scales || !g.neg_sz || !g.planes || !g.route || !g.out ||
        g.activation < 0 || g.activation > MS_EPILOGUE_GELU_TANH || g.activation == MS_EPILOGUE_BF16_RESIDUAL ||
        g.m <= 0 || g.n <= 0 || g.k <= 0)
        return cudaErrorInvalidValue;
    const int groups = (g.k + 127) / 128;
    if (g.engine == 71) {
        if (g.cta_group != 2) return cudaErrorNotSupported;
        if (g.m == 149 && g.n == 2048 && (g.k == 6144 || g.k == 8192))
            return launch<2,160,1,true,true>(g,stream);
        if ((g.m == 287 && g.k == 11008 && g.n == 4096) ||
            (g.m == 261 && g.k == 4096 && g.n == 1024))
            return launch<2,128,3,true,true>(g,stream);
        if (g.m == 256 && g.k == 4304 && g.n == 1152)
            return launch<2,128,2,true,true>(g,stream);
        return cudaErrorNotSupported;
    }
    if (g.m >= 32 && g.m < 64 && g.cta_group == 2 && !(groups % 2) && groups <= 128) {
        if (g.engine == 26 || g.engine == 66)
            return launch<2,128,1,true,true>(g,stream);
    }
    if (g.engine == 66 || (g.engine == 26 && groups > 32)) {
        if (g.cta_group != 2 || g.m < 64 || groups <= 32 || groups > 128 || groups % 2)
            return cudaErrorNotSupported;
        if (g.engine == 66) return launch<2, 160, 2, true, true>(g, stream);
        return launch<2, 144, 2, true, true>(g, stream);
    }
    if (groups % 2 || groups > 32)
        return cudaErrorNotSupported;
    if (g.engine == 55) {
        if (g.cta_group != 2 || g.m != 149 || g.k != 2048 || g.n % 8)
            return cudaErrorNotSupported;
        return launch_async<2, 149, RegisterSchedule::DeepPrefix>(g, stream);
    }
    if (g.engine == 62) {
        if (!StreamKTail149::supports(g.m, g.n, g.k) || g.cta_group != 2)
            return cudaErrorNotSupported;
        if (!g.workspace || (reinterpret_cast<uintptr_t>(g.workspace) & 15u) ||
            g.workspace_bytes < StreamKTail149::bytes)
            return cudaErrorInvalidValue;
        auto rc = launch_async<2, 149, RegisterSchedule::CompactStreamK>(g, stream);
        if (rc != cudaSuccess)
            return rc;
        const dim3 grid((g.m + 3) / 4, StreamKTail149::tail_tiles);
        reduce_stream_k_tail<true, StreamKTail149><<<grid, 256, 0, stream>>>(g);
        return cudaGetLastError();
    }
    if (g.engine == 56 || g.engine == 59) {
        if (!StreamKTail::supports(g.m, g.n, g.k) || g.cta_group != 2)
            return cudaErrorNotSupported;
        const bool compact = g.engine == 59;
        if (!g.workspace || (reinterpret_cast<uintptr_t>(g.workspace) & 15u) ||
            g.workspace_bytes < StreamKTail::workspace_bytes(compact))
            return cudaErrorInvalidValue;
        auto rc = compact ? launch_async<2, 287, RegisterSchedule::CompactStreamK>(g, stream)
                          : launch_async<2, 287, RegisterSchedule::StreamK>(g, stream);
        if (rc != cudaSuccess)
            return rc;
        if (compact)
            return ps::reduce_compact_tail(g, stream);
        constexpr int threads = 256;
        const dim3 grid((g.m + 3) / 4, StreamKTail::tail_tiles);
        reduce_stream_k_tail<false><<<grid, threads, 0, stream>>>(g);
        return cudaGetLastError();
    }
    if (g.engine == 35 || g.engine == 40 || g.engine == 43 || g.engine == 45 || g.engine == 50 || g.engine == 51) {
        if ((g.cta_group != 1 && g.cta_group != 2) || g.n % 8)
            return cudaErrorNotSupported;
        if (g.engine == 51) {
            if (g.cta_group == 2 && g.m == 149 && g.n == 12288 && g.k == 2048)
                return launch_async<2, 149, RegisterSchedule::FixedMatrix149>(g, stream);
            if (g.m == 149 && g.k == 2048)
                return g.cta_group == 1 ? launch_async<1, 149, RegisterSchedule::Rotated>(g, stream)
                                        : launch_async<2, 149, RegisterSchedule::Rotated>(g, stream);
            if (g.m == 287 && g.k == 4096)
                return g.cta_group == 1 ? launch_async<1, 287, RegisterSchedule::Rotated>(g, stream)
                                        : launch_async<2, 287, RegisterSchedule::Rotated>(g, stream);
            return cudaErrorNotSupported;
        }
        if (g.engine == 50) {
            if (g.cta_group != 2)
                return cudaErrorNotSupported;
            if (g.m == 149 && g.k == 2048)
                return launch_async<2, 149, RegisterSchedule::MatrixStore>(g, stream);
            if (g.m == 287 && g.k == 4096)
                return launch_async<2, 287, RegisterSchedule::MatrixStore>(g, stream);
            return cudaErrorNotSupported;
        }
        if (g.engine == 45) {
            if (g.m != 149 || g.k != 2048 || g.cta_group != 2)
                return cudaErrorNotSupported;
            return launch_async<2, 149, RegisterSchedule::CachedActivation>(g, stream);
        }
        if (g.engine == 43) {
            if (g.m != 287 || g.k != 4096)
                return cudaErrorNotSupported;
            if (g.cta_group == 2 && g.n >= 16384)
                return launch_async<2, 287, RegisterSchedule::FixedPrefixMatrixStore>(g, stream);
            return g.cta_group == 1 ? launch_async<1, 287, RegisterSchedule::Wide>(g, stream)
                                    : launch_async<2, 287, RegisterSchedule::Wide>(g, stream);
        }
        if (g.engine == 40) {
            if (g.m == 149 && g.k == 2048)
                return g.cta_group == 1 ? launch_async<1, 149, RegisterSchedule::Prefetch>(g, stream)
                                        : launch_async<2, 149, RegisterSchedule::Prefetch>(g, stream);
            if (g.m == 287 && g.k == 4096)
                return g.cta_group == 1 ? launch_async<1, 287, RegisterSchedule::Prefetch>(g, stream)
                                        : launch_async<2, 287, RegisterSchedule::Prefetch>(g, stream);
            return cudaErrorNotSupported;
        }
        if (g.m == 149 && g.k == 2048)
            return g.cta_group == 1 ? launch_async<1, 149>(g, stream) : launch_async<2, 149>(g, stream);
        if (g.m == 287 && g.k == 4096)
            return g.cta_group == 1 ? launch_async<1, 287>(g, stream) : launch_async<2, 287>(g, stream);
        return cudaErrorNotSupported;
    }
    if (g.engine == 26) {
        if (g.m == 149 && groups <= 16)
            return g.cta_group == 1 ? launch<1, 152, 1, true>(g, stream) : launch<2, 160, 1, true>(g, stream);
        if (g.m == 287)
            return g.cta_group == 1 ? launch<1, 144, 1, true>(g, stream) : launch<2, 144, 2, true>(g, stream);
        return g.cta_group == 1 ? launch<1, 128, 1, true>(g, stream) : launch<2, 128, 2, true>(g, stream);
    }
    if (g.engine == 22) {
        if (g.cta_group != 2)
            return cudaErrorNotSupported;
        return g.m == 287 ? launch<2, 144, 2>(g, stream) : launch<2, 128, 2>(g, stream);
    }
    if (g.m == 149 && groups <= 16)
        return g.cta_group == 1 ? launch<1, 152>(g, stream) : launch<2, 160>(g, stream);
    if (g.m == 287)
        return g.cta_group == 1 ? launch<1, 144>(g, stream) : launch<2, 144>(g, stream);
    return g.cta_group == 1 ? launch<1, 128>(g, stream) : launch<2, 128>(g, stream);
}
