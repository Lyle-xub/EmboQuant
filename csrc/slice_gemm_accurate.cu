// QG128 progressive affine codes -> row-scaled INT8 -> native S32 Tensor Core.
// The row scale is derived from the canonical metadata on chip. No row scale
// or quantized weight copy is allocated in global memory.
#include "emboquant/api.h"
#include "emboquant/byte_operand_maps.cuh"
#include "emboquant/register_planes.cuh"
#include "emboquant/int8_progressive.cuh"
#include "emboquant/unary_epilogue.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <humming/utils/ptx/tcgen05.cuh>
#include <humming/utils/ptx/barrier.cuh>
#include <humming/utils/ptx/tma.cuh>

namespace {
using Maps = emboquant::ByteOperandMaps;

template <int Tokens, int MT, int G>
struct Stage {
    alignas(1024) uint8_t x[MT][Tokens / G][128];
    alignas(1024) uint8_t w[128][128];
};

template <int Tokens, int Stages, int MT, int G>
struct Shared {
    Stage<Tokens, MT, G> ring[Stages];
    uint64_t full[Stages], ready[Stages], done[Stages];
    uint32_t tmem;
    float dequant[128];
    // The dynamic allocation continues with row-major QG128 coefficients.
};

#if !defined(__CUDA_ARCH__) || defined(__CUDA_ARCH_FEAT_SM110_ALL)
__device__ __forceinline__ void init_bar(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" ::"r"(cast_smem_ptr_to_uint(b)), "r"(count)
                 : "memory");
}

template <int P, int Tokens, int Stages, int Workers, int MT, bool Permuted, int G>
__device__ void mainloop(const MsGemm& g, const Maps& maps, Shared<Tokens, Stages, MT, G>& sh, float2* meta,
                         int n0, int m0) {
    const int tid = threadIdx.x, lane = tid % 32, groups = (g.k + 127) / 128;
    constexpr int nthreads = 128 + Workers;

    // Each warp scans one row at a time; consecutive lanes load consecutive
    // QG128 affine pairs. Reuse this transpose over all 128 weights per group.
    // Odd pitch avoids shared-bank aliases between consecutive weight rows.
    int pitch = groups | 1;
    auto* lutmeta = reinterpret_cast<uint2*>(meta);
    if (groups <= 32) {
        const int lanes = groups <= 8 ? 8 : groups <= 16 ? 16 : 32;
        const int kg = lane & (lanes - 1);
        for (int r = tid / lanes; r < 128; r += nthreads / lanes) {
            float scale = 0.f, offset = 0.f;
            if (kg < groups) {
                int index = min(n0 + r, g.n - 1) * groups + kg;
                scale = float(static_cast<const half*>(g.scales)[index]);
                offset = float(static_cast<const half*>(g.neg_sz)[index]);
            }
            float peak = fmaxf(fabsf(offset), fabsf(4.f * scale + offset));
            for (int d = lanes / 2; d; d >>= 1)
                peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d, lanes));
            if (kg == 0) sh.dequant[r] = peak > 0.f ? peak / 124.f : 1.f;
            if (kg < groups) {
                float inv = peak > 0.f ? __fdividef(124.f, peak) : 1.f;
                lutmeta[r * pitch + kg] = emboquant::i8::group_coefficients<P, Permuted>(scale, offset, inv);
            }
        }
    } else {
        for (int r = tid / 32; r < 128; r += nthreads / 32) {
            int n = min(n0 + r, g.n - 1);
            float peak = 0.f;
            for (int kg = lane; kg < groups; kg += 32) {
                int idx = n * groups + kg;
                float s = float(static_cast<const half*>(g.scales)[idx]);
                float a = float(static_cast<const half*>(g.neg_sz)[idx]);
                peak = fmaxf(peak, fmaxf(fabsf(a), fabsf(4.f * s + a)));
                meta[r * pitch + kg] = make_float2(s, a);
            }
#pragma unroll
            for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
            float inv = peak > 0.f ? __fdividef(124.f, peak) : 1.f;
            if (lane == 0) sh.dequant[r] = peak > 0.f ? peak / 124.f : 1.f;
            for (int kg = lane; kg < groups; kg += 32) {
                auto a = meta[r * pitch + kg];
                lutmeta[r * pitch + kg] = emboquant::i8::group_coefficients<P, Permuted>(a.x, a.y, inv);
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        for (int kg = 0; kg < groups; ++kg) {
            int s = kg % Stages, phase = (kg / Stages) & 1;
            if (kg >= Stages) mbarrier_wait(&sh.done[s], phase ^ 1);
            auto& st = sh.ring[s];
            tma_expect_tx(&sh.full[s], sizeof(st.x));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                tma_load_2d(&maps.x, st.x[mt], &sh.full[s], kg * 128,
                            m0 + mt * Tokens + (blockIdx.x % G) * (Tokens / G));
        }
    } else if (tid == 32 && blockIdx.x % G == 0) {
        for (int kg = 0; kg < groups; ++kg) {
            int s = kg % Stages, phase = (kg / Stages) & 1;
            mbarrier_wait(&sh.ready[s], phase);
            tcgen05_fence_after_thread_sync();
            auto& st = sh.ring[s];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    tcgen05_mma_i8<Tokens, G>(sh.tmem + mt * Tokens, tcgen05_smem_desc<128>(st.w[0] + j * 32),
                                              tcgen05_smem_desc<128>(st.x[mt][0] + j * 32), kg || j);
            }
            tcgen05_commit<G>(cast_smem_ptr_to_uint(&sh.done[s]));
        }
    } else if (tid >= 128) {
        int work = tid - 128;
        constexpr int packets = 512 / Workers;
        emboquant::PlanePair<P> pending[packets];
#pragma unroll
        for (int j = 0; j < packets; ++j) pending[j].load(g, n0, work + j * Workers, 0, groups);
        for (int kg = 0; kg < groups; ++kg) {
            int s = kg % Stages, phase = (kg / Stages) & 1;
            emboquant::PlanePair<P> current[packets];
#pragma unroll
            for (int j = 0; j < packets; ++j) {
                current[j] = pending[j];
                if (kg + 1 < groups) pending[j].load(g, n0, work + j * Workers, kg + 1, groups);
            }
            mbarrier_wait(&sh.full[s], phase);
            auto& st = sh.ring[s];
#pragma unroll
            for (int j = 0; j < packets; ++j) {
                int i = 2 * (work + j * Workers);
                int r = (i / 64) * 8 + i % 8, k16 = (i / 8) % 8;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    int row = r + h;
                    uint32_t v[P];
#pragma unroll
                    for (int p = 0; p < P; ++p) v[p] = h ? current[j].words[p].y : current[j].words[p].x;
                    uint4 reg = emboquant::i8::decode_int8<P, Permuted>(v, lutmeta[row * pitch + kg]);
                    if constexpr (!Permuted) reg = emboquant::i8::transpose_bytes(reg);
                    int byte = (k16 ^ (row & 7)) * 16;
                    *reinterpret_cast<uint4*>(st.w[row] + byte) = reg;
                }
            }
            tma_fence_async_shared();
            __syncwarp();
            if (lane == 0) {
                if constexpr (G == 1)
                    mbarrier_arrive(&sh.ready[s]);
                else {
                    auto addr = cast_smem_ptr_to_uint(&sh.ready[s]);
                    uint32_t peer;
                    asm("mapa.shared::cluster.u32 %0,%1,0;" : "=r"(peer) : "r"(addr));
                    asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _,[%0];" ::"r"(peer)
                                 : "memory");
                }
            }
        }
    }
    __syncthreads();
    // All issuing lanes have committed the final generation before the parity wait.
    mbarrier_wait(&sh.done[(groups - 1) % Stages], ((groups - 1) / Stages) & 1);
    tcgen05_fence_after_thread_sync();
    for (int j = tid / 128 * 8; j < MT * Tokens; j += nthreads / 128 * 8) {
        uint32_t v[8];
        tcgen05_ld_32x32b_x8(sh.tmem + j + ((tid & 96) << 16), v);
        tcgen05_wait_ld();
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            int m = m0 + j + c, col = n0 + tid % 128;
            if (m < g.m && col < g.n) {
                size_t idx = size_t(m) * g.n + col;
                float a = sh.dequant[tid % 128] * static_cast<const float*>(g.row_scale)[m];
                float z = float(int32_t(v[c])) * a;
                if (g.bias) z += float(static_cast<const __nv_bfloat16*>(g.bias)[col]);
                if (g.residual) {
                    if (g.activation == MS_EPILOGUE_BF16_RESIDUAL)
                        z = float(__float2bfloat16_rn(z));
                    z += float(static_cast<const __nv_bfloat16*>(g.residual)[idx]);
                }
                if (g.activation && g.activation != MS_EPILOGUE_BF16_RESIDUAL)
                    z = emboquant::unary_epilogue::apply(z, g.activation);
                static_cast<__nv_bfloat16*>(g.out)[idx] = __float2bfloat16_rn(z);
            }
        }
    }
}
#endif

template <int Tokens, int Stages, int Workers, int MT, bool Permuted, int G>
__global__ void accurate_kernel(const __grid_constant__ Maps maps, MsGemm g) {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM110_ALL)
    __trap();
#else
    extern __shared__ __align__(1024) uint8_t storage[];
    using Block = Shared<Tokens, Stages, MT, G>;
    auto& sh = *reinterpret_cast<Block*>(storage);
    auto* meta = reinterpret_cast<float2*>(storage + sizeof(Block));
    int tid = threadIdx.x;
    if (tid < 32)
        tcgen05_alloc<static_next_power_of_2(MT * Tokens < 32 ? 32 : MT * Tokens), G>(
            cast_smem_ptr_to_uint(&sh.tmem));
    int mtiles = (g.m + MT * Tokens - 1) / (MT * Tokens);
    int tile = blockIdx.x / G;
    if (tid < Stages) {
        init_bar(&sh.full[tid], 1);
        init_bar(&sh.ready[tid], Workers / 32 * G);
        init_bar(&sh.done[tid], 1);
    }

    mbarrier_init_sync<G == 2>();
    int n0 = (tile / mtiles * G + blockIdx.x % G) * 128, m0 = tile % mtiles * Tokens * MT;
    switch (*g.route >> 1) {
        case 1:
            mainloop<1, Tokens, Stages, Workers, MT, Permuted, G>(g, maps, sh, meta, n0, m0);
            break;
        case 2:
            mainloop<2, Tokens, Stages, Workers, MT, Permuted, G>(g, maps, sh, meta, n0, m0);
            break;
        case 3:
            mainloop<3, Tokens, Stages, Workers, MT, Permuted, G>(g, maps, sh, meta, n0, m0);
            break;
        default:
            mainloop<4, Tokens, Stages, Workers, MT, Permuted, G>(g, maps, sh, meta, n0, m0);
    }
    tcgen05_fence_before_thread_sync();
    mbarrier_init_sync<G == 2>();
    if (tid < 32) tcgen05_dealloc<static_next_power_of_2(MT * Tokens < 32 ? 32 : MT * Tokens), G>(sh.tmem);
#endif
}

template <int T, int S, int W, int MT, bool Permuted, int G>
int launch(const MsGemm& g, cudaStream_t stream) {
    const int kg = (g.k + 127) / 128;
    Maps maps{};
    if (auto err = emboquant::encode_byte_operands(maps, g, T / G); err != cudaSuccess) return err;
    int bytes = sizeof(Shared<T, S, MT, G>) + (kg | 1) * 128 * sizeof(uint2);
    auto kernel = accurate_kernel<T, S, W, MT, Permuted, G>;
    auto e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (e != cudaSuccess) return e;
    int clusters = ((g.n + G * 128 - 1) / (G * 128)) * ((g.m + MT * T - 1) / (MT * T));
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {G, 1, 1};
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(clusters * G);
    cfg.blockDim = dim3(128 + W);
    cfg.dynamicSmemBytes = bytes;
    cfg.stream = stream;
    if constexpr (G == 2) {
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&cfg, kernel, maps, g);
}
template <int G, bool Permuted>
int dispatch(const MsGemm& g, cudaStream_t stream) {
    if (g.m <= 32) return launch<32, 2, 256, 1, Permuted, G>(g, stream);
    if (g.m <= 64) return launch<64, 2, 256, 1, Permuted, G>(g, stream);
    if constexpr (Permuted && G == 2) {
        // With only three column tiles, 512-row tiles leave eight of ten
        // cluster slots idle in the last wave. A 192x2 row tile gives 18
        // clusters in two waves and retains weight reuse over both MMAs.
        if (g.m == 2048 && g.n == 768 && g.k == 3072)
            return launch<192, 3, 512, 2, Permuted, G>(g, stream);
    }
    if (g.m == 2048 && (g.k == 768 || g.k == 3072) &&
        (g.n == 768 || g.n == 2304 || g.n == 3072))
        return launch<256, (G == 2 ? 3 : 2), 512, 2, Permuted, G>(g, stream);
    if (g.n < 2048 && g.m >= 384 && g.k <= 2048) return launch<256, 3, 512, 1, Permuted, G>(g, stream);
    if ((g.n < 2048 || g.m <= 160) && g.k <= 4096) return launch<160, 3, 512, 1, Permuted, G>(g, stream);
    if (g.m == 287) {
        if constexpr (G == 2) return launch<160, 3, 512, 2, Permuted, G>(g, stream);
        return launch<160, 2, 512, 2, Permuted, G>(g, stream);
    }
    if (g.m >= 384 && g.k <= 2048) return launch<256, (G == 2 ? 3 : 2), 512, 2, Permuted, G>(g, stream);
    return launch<128, 2, 512, 1, Permuted, G>(g, stream);
}
}  // namespace

int ms_launch_accurate(const MsGemm& g, cudaStream_t stream) {
    if (g.m <= 0 || g.n <= 0 || g.k <= 0 || !g.fp8 || (g.fp8_layout != 3 && g.fp8_layout != 5) ||
        !g.row_scale || !g.planes || !g.scales || !g.neg_sz || !g.route || !g.out ||
        g.activation < 0 || g.activation > MS_EPILOGUE_GELU_TANH ||
        (g.activation == MS_EPILOGUE_BF16_RESIDUAL && !g.residual) ||
        (g.cta_group != 1 && g.cta_group != 2))
        return cudaErrorInvalidValue;
    if (g.cta_group == 2)
        return g.fp8_layout == 5 ? dispatch<2, true>(g, stream) : dispatch<2, false>(g, stream);
    return g.fp8_layout == 5 ? dispatch<1, true>(g, stream) : dispatch<1, false>(g, stream);
}
