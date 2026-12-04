// Centered MoBiQuant MXFP8 candidate. The UE8M0 exponent is replicated over
// the four block32 scales of a QG128 group. The E4M3 weight encodes the
// remaining mantissa times the signed centered code. A final FP16 tensor
// operation accumulates the beta times activation-group-sum correction into
// the existing FP32 TMEM tile. The only global output is the BF16 result.
#include "emboquant/api.h"
#include "emboquant/byte_operand_maps.cuh"
#include "emboquant/register_planes.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <humming/utils/ptx/tcgen05.cuh>
#include <humming/utils/ptx/barrier.cuh>
#include <humming/utils/ptx/tma.cuh>

namespace {
using Maps = emboquant::ByteOperandMaps;
template <int T>
struct Stage {
    alignas(1024) uint8_t x[T][128];
    alignas(1024) uint8_t w[128][128];
    alignas(16) uint32_t sfw[128];
};
template <int T, int S>
struct Shared {
    Stage<T> ring[S];
    alignas(16) uint32_t unit[128];
    uint64_t full[S], ready[S], retired[S], correction;
    uint32_t tmem;
};
#if !defined(__CUDA_ARCH__) || defined(__CUDA_ARCH_FEAT_SM110_ALL)
__device__ __forceinline__ void init_bar(uint64_t* p, int c) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" ::"r"(cast_smem_ptr_to_uint(p)), "r"(c) : "memory");
}
__device__ __forceinline__ uint32_t spread4(uint32_t d) {
    d = (d | (d << 12)) & 0x000f000fu;
    return (d | (d << 6)) & 0x03030303u;
}
template <int P>
__device__ __forceinline__ uint32_t cvt2(uint32_t q, __half2 slope) {
    constexpr int center = 1 << (2 * P - 1);
    uint32_t v = 0x64006400u | (q & 255) | ((q & 0xff00u) << 8);
    __half2 data = __halves2half2(__ushort_as_half(uint16_t(v)), __ushort_as_half(uint16_t(v >> 16)));
    data = __hmul2(__hsub2(data, __float2half2_rn(1024.f + center)), slope);
    uint32_t pair =
        uint32_t(__half_as_ushort(__low2half(data))) | (uint32_t(__half_as_ushort(__high2half(data))) << 16);
    uint16_t code;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0,%1;" : "=h"(code) : "r"(pair));
    return code;
}
template <int P>
__device__ __forceinline__ uint4 decode(const uint32_t (&v)[P], __half2 slope) {
    if constexpr (P == 1) {
        unsigned one = __nv_fp8_e4m3(__low2float(slope)).__x;
        unsigned lut = (one + 8u + 128u) | ((one | 128u) << 8) | (one << 24);
        uint4 ret;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t d = v[0] >> (j * 8);
            unsigned selectors = (d & 3) | ((d & 12) << 2) | ((d & 48) << 4) | ((d & 192) << 6);
            reinterpret_cast<uint32_t*>(&ret)[j] = __byte_perm(lut, lut, selectors);
        }
        return ret;
    }
    uint4 ret;
    auto* out = reinterpret_cast<uint32_t*>(&ret);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t q = 0;
#pragma unroll
        for (int i = 0; i < P; ++i) q = (q << 2) | spread4((v[i] >> (j * 8)) & 255);
        out[j] = cvt2<P>(q, slope) | (cvt2<P>(q >> 16, slope) << 16);
    }
    return ret;
}
__device__ __forceinline__ float fp8sum(uint32_t v) {
    auto lo = __nv_cvt_fp8x2_to_halfraw2(uint16_t(v), __NV_E4M3);
    auto hi = __nv_cvt_fp8x2_to_halfraw2(uint16_t(v >> 16), __NV_E4M3);
    return __low2float(__half2(lo)) + __high2float(__half2(lo)) + __low2float(__half2(hi)) +
           __high2float(__half2(hi));
}
template <int P, int T, int S, int W>
__device__ void body(const MsGemm& g, const Maps& maps, Shared<T, S>& sm, half* beta, half* sums, int n0,
                     int m0) {
    int tid = threadIdx.x, lane = tid % 32, groups = (g.k + 127) / 128;
    constexpr int parts = (T + 127) / 128;
    if (g.fp8_group_sums) {
        // The fused producer has already reduced each K128 once. Copy each
        // scalar in coalesced row order directly into the correction tile.
        const auto* group_sums = static_cast<const float*>(g.fp8_group_sums);
        for (int i = tid; i < T * groups; i += blockDim.x) {
            int r = i / groups, kg = i % groups;
            float v = r + m0 < g.m ? group_sums[size_t(r + m0) * groups + kg] : 0.f;
            sums[(kg / 32 * T + r) * 32 + (kg % 32 ^ ((r & 6) * 4))] = __float2half_rn(v);
        }
        tma_fence_async_shared();
    }
    if (tid == 0) {
        for (int kg = 0; kg < groups; ++kg) {
            int s = kg % S, phase = (kg / S) & 1;
            auto& st = sm.ring[s];
            if (kg >= S) mbarrier_wait(&sm.retired[s], phase ^ 1);
            tma_expect_tx(&sm.full[s], sizeof(st.x));
            tma_load_2d(&maps.x, st.x, &sm.full[s], kg * 128, m0);
        }
    } else if (tid == 32) {
        for (int kg = 0; kg < groups; ++kg) {
            int s = kg % S, phase = (kg / S) & 1;
            auto& st = sm.ring[s];
            mbarrier_wait(&sm.ready[s], phase);
            tcgen05_fence_after_thread_sync();
            uint32_t sw = sm.tmem + T + s * 4, sx = sm.tmem + T + S * 4;
            if (kg == 0) {
#pragma unroll
                for (int part = 0; part < parts; ++part) tcgen05_cp_scale<1>(sx + part * 4, sm.unit);
            }
            tcgen05_cp_scale<1>(sw, st.sfw);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                tcgen05_mma_mxf8f6f4<T, 0, 0>(sm.tmem, tcgen05_smem_desc<128>(st.w[0] + j * 32),
                                              tcgen05_smem_desc<128>(st.x[0] + j * 32), sw, sx, j, kg || j);
            tcgen05_commit(cast_smem_ptr_to_uint(&sm.retired[s]));
        }
    } else if (tid >= 128) {
        int work = tid - 128;
        constexpr int packets = 512 / W;
        emboquant::PlanePair<P> pending[packets];
#pragma unroll
        for (int j = 0; j < packets; ++j) pending[j].load(g, n0, work + j * W, 0, groups);
        for (int kg = 0; kg < groups; ++kg) {
            int s = kg % S, phase = (kg / S) & 1;
            auto& st = sm.ring[s];
            emboquant::PlanePair<P> current[packets];
#pragma unroll
            for (int j = 0; j < packets; ++j) {
                current[j] = pending[j];
                if (kg + 1 < groups) pending[j].load(g, n0, work + j * W, kg + 1, groups);
            }
            mbarrier_wait(&sm.full[s], phase);
            if (!g.fp8_group_sums) {
                for (int r = work / 32; r < T; r += W / 32) {
                    unsigned v = *reinterpret_cast<const uint32_t*>(st.x[r] + (lane * 4 ^ ((r & 7) * 16)));
                    float sum = fp8sum(v);
#pragma unroll
                    for (int delta = 16; delta; delta >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, delta);
                    if (lane == 0)
                        sums[(kg / 32 * T + r) * 32 + (kg % 32 ^ ((r & 6) * 4))] = __float2half_rn(sum);
                }
            }
#pragma unroll
            for (int j = 0; j < packets; ++j) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    int i = (work + j * W) * 2 + h;
                    uint32_t v[P];
#pragma unroll
                    for (int p = 0; p < P; ++p) v[p] = h ? current[j].words[p].y : current[j].words[p].x;
                    int r = (i / 64) * 8 + i % 8, k16 = (i / 8) % 8;
                    int idx = min(g.n - 1, n0 + r) * groups + kg;
                    float sc = float(static_cast<const half*>(g.scales)[idx]) / float(1 << (2 * (P - 1)));
                    uint32_t exp = (__float_as_uint(sc) >> 23) & 255;
                    float mant = __uint_as_float((__float_as_uint(sc) & 0x7fffff) | 0x3f800000);
                    if (k16 == 0) {
                        beta[(kg / 32 * 128 + r) * 32 + (kg % 32 ^ ((r & 6) * 4))] = __float2half_rn(fmaf(
                            float(1 << (2 * P - 1)) + .5f, sc, float(static_cast<const half*>(g.neg_sz)[idx])));
                        st.sfw[(r % 32) * 4 + r / 32] = exp * 0x01010101u;
                    }
                    *reinterpret_cast<uint4*>(st.w[r] + (k16 * 16 ^ ((r & 7) * 16))) =
                        decode<P>(v, __float2half2_rn(mant));
                }
            }
            tma_fence_async_shared();
            __syncwarp();
            if (lane == 0) mbarrier_arrive(&sm.ready[s]);
        }
    }
    __syncthreads();
    mbarrier_wait(&sm.retired[(groups - 1) % S], ((groups - 1) / S) & 1);
    tcgen05_fence_after_thread_sync();
    if (tid == 32) {
        constexpr uint32_t desc = (1u << 4) | ((T / 8) << 17) | (8u << 24);
        for (int z = 0; z < (groups + 15) / 16; ++z) {
            uint64_t aa = tcgen05_smem_desc<64>(beta + z / 2 * 128 * 32 + z % 2 * 16);
            uint64_t bb = tcgen05_smem_desc<64>(sums + z / 2 * T * 32 + z % 2 * 16);
            asm volatile(
                "{ .reg .pred p; setp.ne.u32 p,%4,0; tcgen05.mma.cta_group::1.kind::f16 "
                "[%0],%1,%2,%3,{%5,%5,%5,%5},p;}" ::"r"(sm.tmem),
                "l"(aa), "l"(bb), "r"(desc), "r"(1), "r"(0)
                : "memory");
        }
        tcgen05_commit(cast_smem_ptr_to_uint(&sm.correction));
    }
    mbarrier_wait(&sm.correction, 0);
    tcgen05_fence_after_thread_sync();
    for (int j = tid / 128 * 8; j < T; j += (W + 128) / 128 * 8) {
        uint32_t v[8];
        tcgen05_ld_32x32b_x8(sm.tmem + j + ((tid & 96) << 16), v);
        tcgen05_wait_ld();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = m0 + j + i, c = n0 + tid % 128;
            if (r < g.m && c < g.n) {
                float y = __uint_as_float(v[i]) * static_cast<const float*>(g.row_scale)[r];
                size_t pos = size_t(r) * g.n + c;
                if (g.bias) y += float(static_cast<const __nv_bfloat16*>(g.bias)[c]);
                if (g.residual) y += float(static_cast<const __nv_bfloat16*>(g.residual)[pos]);
                static_cast<__nv_bfloat16*>(g.out)[pos] = __float2bfloat16_rn(y);
            }
        }
    }
}
#endif
template <int T, int S, int W>
__global__ void kernel(const __grid_constant__ Maps maps, MsGemm g) {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM110_ALL)
    __trap();
#else
    extern __shared__ __align__(1024) char storage[];
    using Block = Shared<T, S>;
    auto& sh = *reinterpret_cast<Block*>(storage);
    auto* beta = reinterpret_cast<half*>(storage + sizeof(Block));
    const int groups = (g.k + 127) / 128;
    int records = ((groups + 31) / 32) * 32;
    auto* sums = beta + records * 128;
    if (threadIdx.x == 0) init_bar(&sh.correction, 1);
    if (groups % 16)
        for (int r = threadIdx.x; r < 128 + T; r += blockDim.x) {
            half* dst =
                r < 128 ? beta + (groups / 32 * 128 + r) * 32 : sums + (groups / 32 * T + r - 128) * 32;
            for (int j = groups % 32; j < (groups + 15) / 16 * 16 - groups / 32 * 32; ++j)
                dst[j ^ ((r & 6) * 4)] = __float2half_rn(0.f);
        }
    constexpr int cols = static_next_power_of_2(T + S * 4 + 4 * ((T + 127) / 128));
    int tid = threadIdx.x;
    if (tid < S) {
        init_bar(&sh.full[tid], 1);
        init_bar(&sh.ready[tid], W / 32);
        init_bar(&sh.retired[tid], 1);
    }
    if (tid < 128) sh.unit[tid] = 0x7f7f7f7fu;
    tma_fence_async_shared();
    if (tid < 32) tcgen05_alloc<cols>(cast_smem_ptr_to_uint(&sh.tmem));
    mbarrier_init_sync<false>();
    int n0 = blockIdx.x * 128, m0 = blockIdx.y * T;
    switch (*g.route >> 1) {
        case 1:
            body<1, T, S, W>(g, maps, sh, beta, sums, n0, m0);
            break;
        case 2:
            body<2, T, S, W>(g, maps, sh, beta, sums, n0, m0);
            break;
        case 3:
            body<3, T, S, W>(g, maps, sh, beta, sums, n0, m0);
            break;
        default:
            body<4, T, S, W>(g, maps, sh, beta, sums, n0, m0);
    }
    tcgen05_fence_before_thread_sync();
    __syncthreads();
    if (tid < 32) tcgen05_dealloc<cols>(sh.tmem);
#endif
}
template <int T, int S = 2, int W = 256>
int launch(const MsGemm& g, cudaStream_t stream) {
    const int kg = (g.k + 127) / 128;
    Maps maps{};
    if (auto err = emboquant::encode_byte_operands(maps, g, T); err != cudaSuccess) return err;
    int bytes = sizeof(Shared<T, S>) + (kg + 31) / 32 * 32 * (128 + T) * sizeof(half);
    auto fn = kernel<T, S, W>;
    auto e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (e != cudaSuccess) return e;
    fn<<<dim3((g.n + 127) / 128, (g.m + T - 1) / T), 128 + W, bytes, stream>>>(maps, g);
    return cudaGetLastError();
}
}  // namespace

int ms_launch_mxf8(const MsGemm& g, cudaStream_t stream) {
    if (g.m <= 0 || g.n <= 0 || g.k <= 0 || !g.fp8 || g.fp8_layout != 0 || !g.row_scale || !g.planes ||
        !g.scales || !g.neg_sz || !g.route || !g.out || g.activation || g.cta_group != 1)
        return cudaErrorInvalidValue;
    if (g.m <= 16) return launch<16>(g, stream);
    if (g.m <= 32) return launch<32>(g, stream);
    if (g.m <= 40) return launch<48>(g, stream);
    if (g.m <= 64) return launch<64>(g, stream);
    if (g.m == 149 || g.m == 287) return launch<160, 2, 512>(g, stream);
    if (g.m >= 384) return launch<256, 2, 512>(g, stream);
    return launch<128, 2, 512>(g, stream);
}
