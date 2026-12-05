#include "emboquant/api.h"
#include "emboquant/nvfp4_decode.cuh"
#include "emboquant/ptx_sm110a.cuh"
#include "emboquant/slice_format.cuh"
#include "../third_party/flashrt/gemm/progressive_collective.cuh"

#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {
using namespace emboquant::umma;
using Barrier = cutlass::arch::ClusterBarrier;
using TxBarrier = cutlass::arch::ClusterTransactionBarrier;
using flash_rt::fp4::progressive::Variant;

struct Maps {
    CUtensorMap a, sfa;
};

template <int Group, int N, int MT> struct Stage {
    static constexpr int rows = N / Group;
    alignas(1024) uint8_t a[MT][128][64];
    alignas(512) uint8_t b[rows][64];
    alignas(16) uint32_t sfa[MT][2][128];
    alignas(16) uint32_t sfb[128];
};

template <int Group, int N, int Stages, int MT> struct Shared {
    Stage<Group, N, MT> stage[Stages];
    uint64_t loaded[Stages], ready[Stages], released[Stages];
    uint32_t tmem;
    static constexpr int sf_stride = MT * 8 + 4;
    static constexpr int used_cols = MT * N + Stages * sf_stride;
    static_assert(used_cols <= 512);
};

#if !defined(__CUDA_ARCH__) || defined(__CUDA_ARCH_FEAT_SM110_ALL)

template <int Group, int N, int Stages, int MT>
__device__ void load_tiles(Shared<Group, N, Stages, MT> &sh, Maps const &maps, int m0, int groups) {
    for (int g = 0; g < groups; ++g) {
        int i = g % Stages, phase = (g / Stages) & 1;
        if (g >= Stages)
            Barrier::wait(&sh.released[i], phase ^ 1);
        auto &st = sh.stage[i];
        auto *bar = &sh.loaded[i];
        TxBarrier::arrive_and_expect_tx(bar, sizeof(st.a) + sizeof(st.sfa));
        constexpr uint64_t cache = 0x1000000000000000ull;
#pragma unroll
        for (int tile = 0; tile < MT; ++tile) {
            int m = m0 + tile * Group * 128;
            cute::SM90_TMA_LOAD_2D::copy(&maps.a, bar, cache, st.a[tile], g * 64, m);
            cute::SM90_TMA_LOAD_2D::copy(&maps.sfa, bar, cache, st.sfa[tile], g * 256, m / 128);
        }
    }
}

// Four lanes own the same output row and four distinct 16-weight K slices.
// These lanes cooperatively synthesize the row's W4 LUT in registers.
template <int P, bool MakeTable>
__device__ __forceinline__ uint32_t row_meta(const MsGemm &arg, int col, int g, int groups, uint2 &lut,
                                             float2 &aff) {
    if (col >= arg.n)
        return 0;
    size_t idx = size_t(col) * groups + g;
    uint8_t sf;
    if constexpr (P == 1) {
        auto *pal = static_cast<const uint8_t *>(arg.palette) + 3 * idx;
        if constexpr (MakeTable) {
            uint32_t a = pal[0], b = pal[1];
            lut.x = (a & 15) | ((a & 240) << 4) | ((b & 15) << 16) | ((b & 240) << 20);
        }
        sf = pal[2];
    } else {
        float step = __half2float(static_cast<const half *>(arg.scales)[idx]) / (1 << (2 * P - 2));
        float off = fmaf(0.5f, step, __half2float(static_cast<const half *>(arg.neg_sz)[idx]));
        float hi = fmaf(float((1 << (2 * P)) - 1), step, off);
        float inv = flash_rt::fp4::progressive::scale_inverse(fmaxf(fabsf(hi), fabsf(off)), sf);
        if constexpr (MakeTable) {
            aff = make_float2(step * inv, off * inv);
            if constexpr (P == 2) {
                unsigned lane = threadIdx.x & 31;
                float j = float((lane >> 3) * 2);
                unsigned v = quantize_pair(fmaf(aff.x, j, aff.y), fmaf(aff.x, j + 8, aff.y)) |
                             (quantize_pair(fmaf(aff.x, j + 1, aff.y), fmaf(aff.x, j + 9, aff.y)) << 8);
                unsigned active = __activemask(), r = lane & 7;
                lut.x = __shfl_sync(active, v, r) | (__shfl_sync(active, v, r + 8) << 16);
                lut.y = __shfl_sync(active, v, r + 16) | (__shfl_sync(active, v, r + 24) << 16);
            }
        }
    }
    return sf * 0x01010101u;
}

__device__ __forceinline__ uint32_t zero_prmt(uint4 t, uint32_t q) {
    uint32_t low, high;
    // PTX generic PRMT sign-replicates bytes for selectors >= 8. All
    // palette bytes have sign bit zero; exactly one lookup contributes.
    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(low) : "r"(t.x), "r"(t.y), "r"(q));
    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(high) : "r"(t.z), "r"(t.w), "r"(q ^ 0x8888));
    return low | high;
}
__device__ __forceinline__ uint2 packed_w4(const uint32_t *p, int stride, uint4 t) {
    uint32_t hi = p[0], lo = p[stride];
    uint32_t even = ((hi << 2) & 0xcccccccc) | (lo & 0x33333333);
    uint32_t odd = (hi & 0xcccccccc) | ((lo >> 2) & 0x33333333);
    return make_uint2(zero_prmt(t, even) | (zero_prmt(t, odd) << 4),
                      zero_prmt(t, even >> 16) | (zero_prmt(t, odd >> 16) << 4));
}

template <int Group, int N, int P, int Stages, int Workers, int MT>
__device__ void transcode(Shared<Group, N, Stages, MT> &sh, const MsGemm &arg, int n0, int rank,
                          int groups) {
    constexpr int rows = N / Group;
    const int tid = threadIdx.x - 64, kk = (tid % 32) / 8;
    const int row0 = n0 + rank * rows;
    const auto *planes = static_cast<const uint32_t *>(arg.planes);
    const int tiles8 = (emboquant::effective_plane_rows(arg.n, arg.plane_rows) + 7) / 8;
    const size_t stride = size_t(tiles8) * groups * 64;
    for (int g = 0; g < groups; ++g) {
        int i = g % Stages, phase = (g / Stages) & 1;
        auto &st = sh.stage[i];
        if (g >= Stages)
            Barrier::wait(&sh.released[i], phase ^ 1);
#pragma unroll
        for (int tile = tid / 32; tile < rows / 8; tile += Workers / 32) {
            int row = tile * 8 + tid % 8, meta = rank * rows + row;
            uint2 lut{};
            float2 aff{};
            auto sf = row_meta<P, true>(arg, n0 + meta, g, groups, lut, aff);
            if (kk == 0) {
                st.sfb[(meta % 32) * 4 + meta / 32] = sf;
                if constexpr (Group == 2) {
                    int peer = meta ^ rows;
                    st.sfb[(peer % 32) * 4 + peer / 32] =
                        row_meta<P, false>(arg, n0 + peer, g, groups, lut, aff);
                }
            }
            uint4 table = make_uint4(lut.x & 0x0f0f0f0f, lut.y & 0x0f0f0f0f, (lut.x >> 4) & 0x0f0f0f0f,
                                     (lut.y >> 4) & 0x0f0f0f0f);
            uint2 packed[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int k16 = kk * 2 + h;
                uint32_t digits[P] = {};
                int tile8 = row0 / 8 + tile;
                if (tile8 < tiles8) {
                    size_t off = (size_t(tile8) * groups + g) * 64 + k16 * 8 + tid % 8;
#pragma unroll
                    for (int p = 0; p < P; ++p)
                        digits[p] = __ldg(planes + p * stride + off);
                }
                if constexpr (P == 2)
                    packed[h] = packed_w4(digits, 1, table);
                else
                    packed[h] = decode16<P>(digits, 1, aff.x, aff.y, lut);
            }
            int byte = (kk * 16) ^ ((row & 6) << 3);
            *reinterpret_cast<uint4 *>(&st.b[row][byte]) =
                make_uint4(packed[0].x, packed[0].y, packed[1].x, packed[1].y);
        }
        // Each rank must see its local activation TMA finish before the
        // leader issues the cluster-wide MMA.
        Barrier::wait(&sh.loaded[i], phase);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if ((tid & 31) == 0) {
            if constexpr (Group == 1)
                Barrier::arrive(&sh.ready[i]);
            else
                Barrier::arrive(&sh.ready[i], 0u, 1u);
        }
    }
}

template <int Group, int N, int Stages, int MT>
__device__ void issue_tiles(Shared<Group, N, Stages, MT> &sh, int groups) {
    for (int g = 0; g < groups; ++g) {
        int i = g % Stages, phase = (g / Stages) & 1;
        Barrier::wait(&sh.ready[i], phase);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        auto &st = sh.stage[i];
        int scale_base = sh.tmem + MT * N + i * sh.sf_stride;
        // Elected warp lane issues all copies, MMAs and the ordered arrival.
        bool leader = cute::elect_one_sync();
        if (leader)
            copy_sf<Group>(scale_base, st.sfb);
#pragma unroll
        for (int tile = 0; tile < MT; ++tile) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int sa = scale_base + 4 + 8 * tile + 4 * h;
                if (leader)
                    copy_sf<Group>(sa, st.sfa[tile][h]);
                Variant<Group, N>::issue(sh.tmem + tile * N, operand(&st.a[tile][0][h * 32]),
                                         operand(&st.b[0][h * 32]), sa, scale_base, g != 0 || h != 0);
            }
        }
        if (leader)
            commit<Group>(&sh.released[i]);
    }
}

template <int Group, int N, int Stages, int Workers, int P, int MT>
__device__ void pipeline(Shared<Group, N, Stages, MT> &sh, const Maps &maps, const MsGemm &arg, int m0,
                         int n0, int rank, int groups) {
    int warp = threadIdx.x / 32;
    if (warp == 0) {
        if (threadIdx.x == 0)
            load_tiles(sh, maps, m0, groups);
    } else if (warp == 1) {
        if (rank == 0)
            issue_tiles(sh, groups);
    } else {
        transcode<Group, N, P, Stages, Workers>(sh, arg, n0, rank, groups);
    }
    Barrier::wait(&sh.released[(groups - 1) % Stages], ((groups - 1) / Stages) & 1);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void read16(uint32_t addr, float (&v)[16]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},[%16];"
                 "tcgen05.wait::ld.sync.aligned;"
                 : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
                   "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]), "=f"(v[13]),
                   "=f"(v[14]), "=f"(v[15])
                 : "r"(addr)
                 : "memory");
}

template <int N, int Workers>
__device__ void write_output(const MsGemm &arg, uint32_t tmem, int m0, int n0) {
    int tid = threadIdx.x;
    if (tid >= Workers)
        return;
    int row = m0 + (tid % 128);
    for (int col = tid / 128 * 16; col < N; col += Workers / 128 * 16) {
        float v[16];
        read16(tmem + col + ((tid & 96) << 16), v);
        int n = n0 + col;
        if (row >= arg.m || n >= arg.n)
            continue;
        size_t id = size_t(row) * arg.n + n;
        auto *out = static_cast<__nv_bfloat16 *>(arg.out) + id;
        if (!arg.bias && !arg.residual && arg.n % 8 == 0 && n + 16 <= arg.n &&
            (reinterpret_cast<uintptr_t>(out) & 15) == 0) {
            alignas(16) __nv_bfloat162 pairs[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                pairs[j] = __floats2bfloat162_rn(v[j * 2], v[j * 2 + 1]);
            auto *src = reinterpret_cast<const uint4 *>(pairs);
            auto *dst = reinterpret_cast<uint4 *>(out);
            dst[0] = src[0];
            dst[1] = src[1];
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j)
                if (n + j < arg.n) {
                    float val = v[j];
                    if (arg.bias)
                        val += float(static_cast<const __nv_bfloat16 *>(arg.bias)[n + j]);
                    if (arg.residual)
                        val += float(static_cast<const __nv_bfloat16 *>(arg.residual)[id + j]);
                    out[j] = __float2bfloat16_rn(val);
                }
        }
    }
}
#endif

template <int Group, int N, int Stages, int Workers, int MT = 1>
__global__ void progressive_tma(const __grid_constant__ Maps maps, const MsGemm arg) {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM110_ALL)
    __trap();
#else
    extern __shared__ __align__(1024) char storage[];
    using Storage = Shared<Group, N, Stages, MT>;
    auto &sh = *reinterpret_cast<Storage *>(storage);
    constexpr int used_cols = Storage::used_cols;
    constexpr int tmem_cols = used_cols <= 128 ? 128 : (used_cols <= 256 ? 256 : 512);
    int tid = threadIdx.x, rank = blockIdx.x % Group;
    if (tid < Stages) {
        Barrier::init(&sh.loaded[tid], 1);
        Barrier::init(&sh.ready[tid], Workers / 32 * Group);
        Barrier::init(&sh.released[tid], 1);
    }
    using Allocator = std::conditional_t<Group == 1, cute::TMEM::Allocator1Sm, cute::TMEM::Allocator2Sm>;
    Allocator alloc;
    if (tid < 32) {
        alloc.allocate(tmem_cols, &sh.tmem);
        alloc.release_allocation_lock();
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    synchronize<Group>();
    int m0 = ((blockIdx.x / Group) * Group * MT + rank) * 128, n0 = blockIdx.y * N;
    int groups = (arg.k + 127) / 128;
    switch (*arg.route >> 1) {
    case 1:
        pipeline<Group, N, Stages, Workers, 1>(sh, maps, arg, m0, n0, rank, groups);
        break;
    case 2:
        pipeline<Group, N, Stages, Workers, 2>(sh, maps, arg, m0, n0, rank, groups);
        break;
    case 3:
        pipeline<Group, N, Stages, Workers, 3>(sh, maps, arg, m0, n0, rank, groups);
        break;
    default:
        pipeline<Group, N, Stages, Workers, 4>(sh, maps, arg, m0, n0, rank, groups);
    }
    // Non-leader TMA lanes and the non-issuing cluster peer can reach the
    // drain early. Join all roles before reading TMEM, since mbarrier phase
    // parity alone cannot distinguish the last reuse of a ring slot.
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
    for (int tile = 0; tile < MT; ++tile) {
        int row = m0 + tile * Group * 128;
        if (row < arg.m)
            write_output<N, Workers>(arg, sh.tmem + tile * N, row, n0);
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    synchronize<Group>();
    if (tid < 32)
        alloc.free(sh.tmem, tmem_cols);
#endif
}

CUresult map_2d(CUtensorMap &map, const void *base, CUtensorMapDataType type, uint64_t x, uint64_t y,
                uint64_t stride, uint32_t bx, uint32_t by,
                CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_NONE) {
    cuuint64_t dimensions[] = {x, y}, strides[] = {stride};
    cuuint32_t box[] = {bx, by}, elem_strides[] = {1, 1};
    return cuTensorMapEncodeTiled(&map, type, 2, const_cast<void *>(base), dimensions, strides, box,
                                  elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                                  CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

template <int Group, int N, int Stages, int Workers, int MT = 1>
int launch(const MsGemm &arg, cudaStream_t stream) {
    Maps maps{};
    uint64_t groups = (uint64_t(arg.k) + 127) / 128;
    if (map_2d(maps.a, arg.fp4, CU_TENSOR_MAP_DATA_TYPE_UINT8, groups * 64, arg.m, groups * 64, 64, 128,
               CU_TENSOR_MAP_SWIZZLE_64B) != CUDA_SUCCESS ||
        map_2d(maps.sfa, arg.sfa, CU_TENSOR_MAP_DATA_TYPE_UINT32, groups * 256,
               (uint64_t(arg.m) + 127) / 128, groups * 1024, 256, 1) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    auto kernel = progressive_tma<Group, N, Stages, Workers, MT>;
    constexpr int bytes = sizeof(Shared<Group, N, Stages, MT>);
    auto err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (err != cudaSuccess)
        return err;
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeClusterDimension;
    attribute.val.clusterDim = {Group, 1, 1};
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3((arg.m + Group * MT * 128 - 1) / (Group * MT * 128) * Group, (arg.n + N - 1) / N);
    cfg.blockDim = Workers + 64;
    cfg.dynamicSmemBytes = bytes;
    cfg.stream = stream;
    cfg.attrs = &attribute;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, maps, arg);
}
} // namespace

int ms_launch_tma(const MsGemm &arg, cudaStream_t stream) {
    // M-major clusters cover consecutive row panels using the same decoded
    // B tile. Fit 1..3 accumulator panels plus scale factors in 512 TMEM columns.
    if (arg.cta_group == 2) {
        if (arg.m <= 256)
            return launch<2, 128, 3, 512, 1>(arg, stream);
        return launch<2, 128, 3, 512, 2>(arg, stream);
    }
    if (arg.m <= 128 || (arg.m <= 256 && arg.n <= 2048))
        return launch<1, 128, 3, 512, 1>(arg, stream);
    if (arg.m > 256 && arg.m <= 384)
        return launch<1, 128, 3, 256, 3>(arg, stream);
    return launch<1, 128, 3, 512, 2>(arg, stream);
}
