#include "emboquant/api.h"
#include "emboquant/slice_format.cuh"
#include "emboquant/unary_epilogue.cuh"
#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int sm_count = 20;
constexpr int max_ctas = 4 * sm_count;

struct Schedule {
    int tiles, useful, grid;
};

Schedule schedule(int n, int k, int tile_n) {
    int tiles = (n - 1) / tile_n + 1;
    int groups = (k - 1) / 128 + 1;
    int useful = tiles >= sm_count ? std::min(max_ctas, tiles)
        : static_cast<int>(std::min<int64_t>(sm_count, int64_t(tiles) * groups));
    return {tiles, useful, (useful + sm_count - 1) / sm_count * sm_count};
}

// Two output warps amortize scheduling on the widest feed-forward projections.
// Narrow action projections distribute their K groups across four/eight warps.
int tile_width(int n) { return n >= 8192 ? 16 : 8; }

__device__ __forceinline__ uint32_t centered_fp8(uint32_t x, uint32_t anchor) {
    asm("sub.rn.f16x2 %0,%0,%1;" : "+r"(x) : "r"(anchor));
    unsigned short pair;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0,%1;" : "=h"(pair) : "r"(x));
    return pair;
}

// Within one K32 instruction a lane consumes eight adjacent logical weights.
// Four even digits form its first B register, four odd digits the second.
// This ordering is shared with the activation producer; all engines use the
// very same weight planes.
__device__ __forceinline__ uint32_t w4_codes(uint32_t q) {
    uint32_t low = __byte_perm(0xcaccced0U, 0xb8c0c4c8U, q & 0x7777);
    uint32_t high = __byte_perm(0x44403800U, 0x4e4c4a48U, q & 0x7777);
    uint32_t mask = __byte_perm(0, 0xffffffffU, (q & 0x8888) >> 1);
    return (low & ~mask) | (high & mask);
}

__device__ __forceinline__ uint32_t expand_nibbles(uint32_t q) {
    q = (q | (q << 8)) & 0x00ff00ff;
    return (q | (q << 4)) & 0x0f0f0f0f;
}

template<int P>
__device__ __forceinline__ uint32_t wide_codes(uint32_t v) {
    // FP16(1024+q) encodes q directly in the low eight mantissa bits.
    constexpr uint32_t anchor = (0x6400U + (1 << (2 * P - 1))) * 0x10001U;
    return centered_fp8(__byte_perm(v, 0x64646464U, 0x4140), anchor)
        | (centered_fp8(__byte_perm(v, 0x64646464U, 0x4342), anchor) << 16);
}

template<int P>
__device__ __forceinline__ void weight_pair(const uint8_t* addr, size_t stride,
                                            uint32_t& even, uint32_t& odd) {
    auto load = [&](int p) -> uint32_t {
        return *reinterpret_cast<const uint16_t*>(addr + p * stride);
    };
    uint32_t d = load(0);
    uint32_t x = d & 0x3333, y = (d >> 2) & 0x3333;
    if constexpr (P == 1) {
        even = __byte_perm(0x3800b8c0U, 0, x);
        odd = __byte_perm(0x3800b8c0U, 0, y);
    } else {
        d = load(1);
        x = (x << 2) | (d & 0x3333);
        y = (y << 2) | ((d >> 2) & 0x3333);
        if constexpr (P == 2) {
            even = w4_codes(x);
            odd = w4_codes(y);
        } else {
            x = expand_nibbles(x);
            y = expand_nibbles(y);
            #pragma unroll
            for (int p = 2; p < P; ++p) {
                d = load(p);
                x = (x << 2) | expand_nibbles(d & 0x3333);
                y = (y << 2) | expand_nibbles((d >> 2) & 0x3333);
            }
            even = wide_codes<P>(x);
            odd = wide_codes<P>(y);
        }
    }
}

__device__ __forceinline__ void mma(float (&d)[4], uint32_t a0, uint32_t a1,
                                   uint32_t a2, uint32_t a3, uint32_t b0,
                                   uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void store_result(const MsGemm& g, int row, int col,
                                              float dot) {
    size_t i = size_t(row) * g.n + col;
    float y = dot * static_cast<const float*>(g.row_scale)[row];
    if (g.bias) y += __bfloat162float(static_cast<const __nv_bfloat16*>(g.bias)[col]);
    if (g.residual) y += __bfloat162float(static_cast<const __nv_bfloat16*>(g.residual)[i]);
    y = emboquant::unary_epilogue::apply(y, g.activation);
    static_cast<__nv_bfloat16*>(g.out)[i] = __float2bfloat16_rn(y);
}

__device__ __forceinline__ uint32_t fp8_to_half2(uint16_t x) {
    uint32_t y;
    asm("cvt.rn.f16x2.e4m3x2 %0,%1;" : "=r"(y) : "h"(x));
    return y;
}

__device__ __forceinline__ uint32_t centered_w4_half2(uint32_t q) {
    // Encode the first two nibbles as 1024+Q, then subtract 1024+8.
    uint32_t raw = ((q | (q << 12)) & 0x000f000f) | 0x64006400;
    asm("sub.f16x2 %0,%0,%1;" : "+r"(raw) : "r"(0x64086408U));
    return raw;
}

// Each HMMA consumes K16. Split the K32 FP8 operand into two exact FP16
// fragments and construct the matching centered weight codes in registers.
template<int P>
__device__ __forceinline__ uint4 low_bit_half_fragments(const uint8_t* addr, size_t stride) {
    uint32_t base = *reinterpret_cast<const uint16_t*>(addr);
    uint32_t even = base & 0x3333, odd = (base >> 2) & 0x3333;
    if constexpr (P == 1) {
        // The four centered FP16 values have zero low bytes. PRMT selects
        // their high bytes; the second permutation inserts the zero bytes.
        even = __byte_perm(0x3c00bcc0U, 0, even);
        odd = __byte_perm(0x3c00bcc0U, 0, odd);
        return make_uint4(__byte_perm(0, even, 0x5040), __byte_perm(0, odd, 0x5040),
                          __byte_perm(0, even, 0x7060), __byte_perm(0, odd, 0x7060));
    } else {
        static_assert(P == 2);
        uint32_t residual = *reinterpret_cast<const uint16_t*>(addr + stride);
        even = (even << 2) | (residual & 0x3333);
        odd = (odd << 2) | ((residual >> 2) & 0x3333);
        return make_uint4(centered_w4_half2(even), centered_w4_half2(odd),
                          centered_w4_half2(even >> 8), centered_w4_half2(odd >> 8));
    }
}

__device__ __forceinline__ void mma16(float (&d)[4], uint4 a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

template<int P, int block_m, int row_tiles, int warp_n, int warp_k, bool swizzled,
         int k_groups = 0, int exact_m = 0>
__device__ void compute_tile(const MsGemm& g, int tile, int g_begin, int g_end,
                             float *part, float *local_parts) {
    constexpr int tile_n = warp_n * 8;
    constexpr int threads = warp_n * warp_k * 32;
    constexpr int center = 1 << (2 * P - 1);
    constexpr bool direct_half = swizzled && k_groups > 0 &&
                                 (P == 2 || (P == 1 && k_groups != 16));
    constexpr float inv_four = 1.f / (1 << (2 * P - 2));
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int warp_col = warp % warp_n, k_part = warp / warp_n;
    int n0 = tile * tile_n + warp_col * 8;
    bool live = n0 < g.n;  // warp-uniform, including an incomplete N tile
    int groups = k_groups ? k_groups : (g.k - 1) / 128 + 1;
    size_t kp = size_t(groups) * 128;
    int c0 = (lane % 4) * 2;
    int r0 = lane / 4;
    int ak = (lane % 4) * 8;
    auto plane = static_cast<const uint8_t*>(g.planes)
        + emboquant::plane_offset(n0 + lane / 4, ak, groups);
    size_t stride = emboquant::plane_stride(emboquant::effective_plane_rows(g.n, g.plane_rows), groups);
    auto a = static_cast<const uint8_t*>(g.fp8);
    auto scales = static_cast<const __half*>(g.scales);
    auto offsets = static_cast<const __half*>(g.neg_sz);
    float acc[row_tiles][4] = {};

    int begin = k_groups ? 0 : g_begin, end = k_groups ? k_groups : g_end;
    for (int group = begin + k_part; live && group < end; group += warp_k) {
        float dots[row_tiles][4] = {}, sums[row_tiles][4] = {};
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint8_t* stripe = plane + size_t(group) * 256 + t * 64;
            uint32_t b0, b1;
            uint4 b_half;
            if constexpr (direct_half) b_half = low_bit_half_fragments<P>(stripe, stride);
            else weight_pair<P>(stripe, stride, b0, b1);
            #pragma unroll
            for (int mt = 0; mt < row_tiles; ++mt) {
                uint4 frag;
                if constexpr (swizzled) {
                    size_t index = ((size_t(mt) * groups + group) * 4 + t) * 32 + lane;
                    frag = reinterpret_cast<const uint4*>(a)[index];
                } else {
                    int row = r0 + mt * 16;
                    size_t k0 = size_t(group) * 128 + t * 32 + ak;
                    auto top = reinterpret_cast<const uint32_t*>(
                        a + size_t(min(row, g.m - 1)) * kp + k0);
                    auto bot = reinterpret_cast<const uint32_t*>(
                        a + size_t(min(row + 8, g.m - 1)) * kp + k0);
                    frag = make_uint4(__byte_perm(top[0], top[1], 0x6420),
                                      __byte_perm(bot[0], bot[1], 0x6420),
                                      __byte_perm(top[0], top[1], 0x7531),
                                      __byte_perm(bot[0], bot[1], 0x7531));
                    mma(sums[mt], frag.x, frag.y, frag.z, frag.w, 0x38383838U, 0x38383838U);
                }
                if constexpr (direct_half) {
                    uint4 low = make_uint4(fp8_to_half2(frag.x), fp8_to_half2(frag.y),
                                           fp8_to_half2(frag.z), fp8_to_half2(frag.w));
                    uint4 high = make_uint4(fp8_to_half2(frag.x >> 16), fp8_to_half2(frag.y >> 16),
                                            fp8_to_half2(frag.z >> 16), fp8_to_half2(frag.w >> 16));
                    mma16(dots[mt], low, b_half.x, b_half.y);
                    mma16(dots[mt], high, b_half.z, b_half.w);
                } else {
                    mma(dots[mt], frag.x, frag.y, frag.z, frag.w, b0, b1);
                }
            }
        }
        // W = s_P * (Q - center) + [neg_sz + s_P * (center + 1/2)].
        // Transfer the bracketed constant onto the row sum of A, keeping
        // all group/row scales and the affine correction in FP32.
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            size_t meta = size_t(n0 + c0 + j) * groups + group;
            float s = __half2float(scales[meta]) * inv_four;
            float offset = fmaf(s, center + 0.5f, __half2float(offsets[meta]));
            #pragma unroll
            for (int mt = 0; mt < row_tiles; ++mt) {
                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    int i = j + 2 * pair;
                    if constexpr (swizzled) {
                        auto group_sums = static_cast<const float*>(g.fp8_group_sums);
                        int ar = min(mt * 16 + r0 + pair * 8, (exact_m ? exact_m : g.m) - 1);
                        sums[mt][i] = group_sums[size_t(ar) * groups + group];
                    }
                    acc[mt][i] = fmaf(dots[mt][i], s,
                                 fmaf(sums[mt][i], offset, acc[mt][i]));
                }
            }
        }
    }

    #pragma unroll
    for (int mt = 0; mt < row_tiles; ++mt) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            // Keep each warp's stores contiguous and free of shared bank conflicts.
            local_parts[(mt * 4 + i) * threads + threadIdx.x] = acc[mt][i];
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < (exact_m ? exact_m : g.m) * tile_n; i += threads) {
        int row = i / tile_n, c = i % tile_n;
        int col = tile * tile_n + c;
        if (col >= g.n) continue;
        int result_lane = (row % 8) * 4 + (c % 8) / 2;
        int slot = (row / 16) * 4 + ((row % 16) / 8) * 2 + c % 2;
        int idx = slot * threads + (c / 8) * 32 + result_lane;
        float sum = 0.f;
        #pragma unroll
        for (int s = 0; s < warp_k; ++s) sum += local_parts[idx + s * warp_n * 32];
        if (part) part[i] = sum;
        else store_result(g, row, col, sum);
    }
    __syncthreads();
}

template<int block_m, int row_tiles, int warp_n, int warp_k, bool swizzled>
__global__ void skinny(MsGemm g, Schedule sched) {
    constexpr int tile_n = warp_n * 8;
    __shared__ float local_parts[warp_k * block_m * tile_n];
    if (blockIdx.x >= sched.useful) return;
    // When N alone cannot fill one wave, partition the K groups across CTAs.
    // Even nondivisible N tile counts use all productive CTAs.
    int first_tile = blockIdx.x, first_block = blockIdx.x, parts = 1;
    if (sched.tiles < sched.useful) {
        first_tile = int(blockIdx.x) * sched.tiles / sched.useful;
        first_block = (first_tile * sched.useful + sched.tiles - 1) / sched.tiles;
        parts = ((first_tile + 1) * sched.useful + sched.tiles - 1) / sched.tiles
                - first_block;
    }
    int groups = (g.k - 1) / 128 + 1;
    int index = blockIdx.x - first_block;
    int g_begin = index * groups / parts, g_end = (index + 1) * groups / parts;
    auto scratch = static_cast<float*>(g.workspace);
    size_t part_size = size_t(g.m) * tile_n;
    float *part = parts > 1 ? scratch + blockIdx.x * part_size : nullptr;
    int planes = *g.route >> 1;
    for (int tile = first_tile; tile < sched.tiles; tile += sched.useful) {
        // One uniform device-side selection per tile; no host route read,
        // per-width launch, or global write of a decoded weight fragment.
        switch (planes) {
            case 1: compute_tile<1, block_m, row_tiles, warp_n, warp_k, swizzled>(
                        g, tile, g_begin, g_end, part, local_parts); break;
            case 2: compute_tile<2, block_m, row_tiles, warp_n, warp_k, swizzled>(
                        g, tile, g_begin, g_end, part, local_parts); break;
            case 3: compute_tile<3, block_m, row_tiles, warp_n, warp_k, swizzled>(
                        g, tile, g_begin, g_end, part, local_parts); break;
            default: compute_tile<4, block_m, row_tiles, warp_n, warp_k, swizzled>(
                        g, tile, g_begin, g_end, part, local_parts); break;
        }
    }
    if (parts == 1) return;

    // Last-arriving CTA performs a deterministic ascending-partition sum.
    // The counter wraps to zero on the last arrival for the next graph replay.
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        auto counts = reinterpret_cast<unsigned*>(scratch + sched.useful * part_size);
        unsigned previous;
        asm volatile("atom.acq_rel.gpu.global.inc.u32 %0,[%1],%2;"
                     : "=r"(previous) : "l"(counts + first_tile), "r"(unsigned(parts - 1))
                     : "memory");
        last = previous == unsigned(parts - 1);
    }
    __syncthreads();
    if (!last) return;
    for (int i = threadIdx.x; i < g.m * tile_n; i += blockDim.x) {
        int row = i / tile_n, col = first_tile * tile_n + i % tile_n;
        if (col >= g.n) continue;
        float sum = 0;
        for (int s = 0; s < parts; ++s) sum += scratch[(first_block + s) * part_size + i];
        store_result(g, row, col, sum);
    }
}

template<int warp_n, int warp_k, bool swizzled>
void launch_tiles(const MsGemm& g, Schedule s, cudaStream_t stream) {
    constexpr int threads = warp_n * warp_k * 32;
    if (g.m <= 16) skinny<16,1,warp_n,warp_k,swizzled><<<s.grid, threads, 0, stream>>>(g, s);
    else if (g.m <= 32) skinny<32,2,warp_n,warp_k,swizzled><<<s.grid, threads, 0, stream>>>(g, s);
    else if (g.m <= 48) skinny<64,3,warp_n,warp_k,swizzled><<<s.grid, threads, 0, stream>>>(g, s);
    else skinny<64,4,warp_n,warp_k,swizzled><<<s.grid, threads, 0, stream>>>(g, s);
}

template<bool swizzled>
void launch(const MsGemm& g, cudaStream_t stream) {
    int width = tile_width(g.n);
    Schedule s = schedule(g.n, g.k, width);
    if (width == 16) launch_tiles<2,2,swizzled>(g, s, stream);
    else if (g.m <= 16 && g.k >= 2048)
        skinny<16, 1, 1, 8, swizzled><<<s.grid, 256, 0, stream>>>(g, s);
    else launch_tiles<1,4,swizzled>(g, s, stream);
}

// Fixed action-head dimensions let the compiler unroll the QG128 loop.
// Each CTA completes its own output tiles; all Split-K sums stay in SMEM.
template<int P, int M, int K, int NW, int KW>
__device__ void full_tiles(const MsGemm& g, float* local_parts) {
    constexpr int block_m = M <= 16 ? 16 : M <= 32 ? 32 : 64;
    constexpr int rows = (M + 15) / 16;
    constexpr int tile_n = NW * 8;
    int tiles = (g.n - 1) / tile_n + 1;
    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        compute_tile<P, block_m, rows, NW, KW, true, K/128, M>(
            g, tile, 0, K/128, nullptr, local_parts);
    }
}

template<int M, int K, int NW, int KW>
__global__ void fixed_k(MsGemm g) {
    constexpr int block_m = M <= 16 ? 16 : M <= 32 ? 32 : 64;
    __shared__ float local_parts[block_m * NW * 8 * KW];
    switch (*g.route >> 1) {
        case 1: full_tiles<1, M, K, NW, KW>(g, local_parts); break;
        case 2: full_tiles<2, M, K, NW, KW>(g, local_parts); break;
        case 3: full_tiles<3, M, K, NW, KW>(g, local_parts); break;
        default: full_tiles<4, M, K, NW, KW>(g, local_parts); break;
    }
}

}  // namespace

extern "C" uint64_t ms_skinny_workspace(int m, int n, int k) {
    if (m < 1 || m > 64 || n < 1 || k < 1) return 0;
    int tile_n = tile_width(n);
    Schedule s = schedule(n, k, tile_n);
    if (s.tiles >= s.useful) return 0;
    return sizeof(float) * (uint64_t(s.useful) * tile_n * m + s.tiles);
}

int ms_launch_skinny(const MsGemm& g, cudaStream_t stream) {
    if (g.m < 1 || g.m > 64 || g.n < 1 || g.k < 1 || !g.fp8 ||
        !g.row_scale || !g.planes || !g.scales || !g.neg_sz || !g.route ||
        !g.out || g.activation < 0 || (g.activation > 2 && g.activation != MS_EPILOGUE_GELU_TANH)) return cudaErrorInvalidValue;
    auto required = ms_skinny_workspace(g.m, g.n, g.k);
    if (required && (!g.workspace || g.workspace_bytes < required))
        return cudaErrorInvalidValue;
    if (g.fp8_layout == 1 && g.fp8_group_sums) {
        // At least 20 independent N tiles permit completely on-chip reduction.
        if (g.n >= 320 && g.m == 10 && g.k == 2048)
            fixed_k<10,2048,1,8><<<schedule(g.n, g.k, 8).grid, 256, 0, stream>>>(g);
        else if (g.n >= 320 && g.m == 10 && g.k == 1024)
            fixed_k<10,1024,2,4><<<schedule(g.n, g.k, 16).grid, 256, 0, stream>>>(g);
        else if (g.n >= 320 && g.m == 32 && g.k == 768)
            fixed_k<32,768,1,4><<<schedule(g.n, g.k, 8).grid, 128, 0, stream>>>(g);
        else if (g.n >= 320 && g.m == 40 && g.k == 1536)
            fixed_k<40,1536,1,4><<<schedule(g.n, g.k, 8).grid, 128, 0, stream>>>(g);
        else launch<true>(g, stream);
    } else if (g.fp8_layout == 0) {
        launch<false>(g, stream);
    } else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
