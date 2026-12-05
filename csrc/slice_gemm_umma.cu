#include "emboquant/api.h"
#include "emboquant/nvfp4_decode.cuh"
#include "emboquant/ptx_sm110a.cuh"
#include "emboquant/slice_format.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace emboquant::umma {
namespace {

template<int Group> struct Stage {
    alignas(512) uint8_t a[128 * 64];
    alignas(512) uint8_t b[(128 / Group) * 64];
    alignas(16) uint32_t sfa[2][128];
    alignas(16) uint32_t sfb[128];  // group scale, replicated across both K64 MMAs
};

template<int Group> struct Shared {
    Stage<Group> stage[2];
    alignas(16) uint32_t raw[4][128 / Group * 8];
    float slope[128], offset[128];
    uint2 lut[128];
    uint64_t done[2];
    uint32_t tmem;
};

#if !defined(__CUDA_ARCH__) || defined(__CUDA_ARCH_FEAT_SM110_ALL)

__device__ __forceinline__ void copy16(void *dst, const void *src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"
                 :: "r"(smem(dst)), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

__device__ __forceinline__ int swizzled(int row, int byte) {
    return row * 64 + (byte ^ ((row & 6) << 3));
}

template<int Group, int P> __device__ void mainloop(const MsGemm &arg, Shared<Group> &sh,
                                          int m0, int n0, int rank, int groups) {
    constexpr int local_n = 128 / Group;
    int tid = threadIdx.x;
    const auto *fp4 = static_cast<const uint8_t *>(arg.fp4);
    const auto *sfa = static_cast<const uint8_t *>(arg.sfa);
    const auto *planes = static_cast<const uint8_t *>(arg.planes);
    size_t stride = plane_stride(effective_plane_rows(arg.n, arg.plane_rows), groups);
    int local_n0 = n0 + rank * local_n;
    for (int g = 0; g < groups; ++g) {
        Stage<Group> &st = sh.stage[g & 1];
        if (g >= 2) {
            wait(&sh.done[g & 1], ((g - 2) / 2) & 1);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        }
        for (int i = tid; i < 128 * 4; i += blockDim.x) {
            int row = i / 4, byte = (i % 4) * 16;
            int m = m0 + row;
            const auto *a = fp4 + (m < arg.m ? size_t(m) * groups * 64 + g * 64 + byte : 0);
            copy16(st.a + swizzled(row, byte), a, m < arg.m);
        }
        // Copy complete 8-row plane tiles, including the initialized row padding.
        #pragma unroll
        for (int p = 0; p < P; ++p) {
            for (int i = tid; i < local_n * 2; i += blockDim.x) {
                int row = local_n0 + (i / 16) * 8;
                size_t src = p * stride + plane_offset(row, g * 128, groups) + (i % 16) * 16;
                copy16(sh.raw[p] + i * 4, planes + (row < arg.n ? src : 0), row < arg.n);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        if (tid < 128) {
            int row = n0 + tid;
            size_t idx = size_t(row) * groups + g;
            uint8_t sf = 0;
            if (row < arg.n) {
                if constexpr (P == 1) {
                    auto *p = static_cast<const uint8_t *>(arg.palette) + idx * 3;
                    uint32_t a = p[0], b = p[1];
                    sh.lut[tid].x = (a & 15) | ((a & 240) << 4) | ((b & 15) << 16) | ((b & 240) << 20);
                    sf = p[2];
                } else {
                    float scale = __half2float(static_cast<const half *>(arg.scales)[idx]);
                    float lo = __half2float(static_cast<const half *>(arg.neg_sz)[idx]);
                    float step = scale / float(1 << (2 * P - 2));
                    float offset = lo + 0.5f * step;
                    float amax = fmaxf(fabsf(offset), fabsf(fmaf(float((1 << (2 * P)) - 1), step, offset)));
                    __nv_fp8_e4m3 block_scale(fmaxf(0x1p-9f, amax * (1.f / 6.f)));
                    sf = block_scale.__x;
                    float inv = 1.f / float(block_scale);
                    if constexpr (P == 2) {
                        float alpha = step * inv, beta = offset * inv;
                        uint32_t codes[2] = {};
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            uint32_t c = quantize_pair(fmaf(alpha, float(i), beta),
                                                       fmaf(alpha, float(i + 8), beta));
                            codes[i / 4] |= c << (8 * (i % 4));
                        }
                        sh.lut[tid] = make_uint2(codes[0], codes[1]);
                    } else {
                        sh.slope[tid] = step * inv;
                        sh.offset[tid] = offset * inv;
                    }
                }
            } else {
                if constexpr (P <= 2) sh.lut[tid] = make_uint2(0, 0);
                else { sh.slope[tid] = 0.f; sh.offset[tid] = 0.f; }
            }
            int sf_index = (tid % 32) * 4 + tid / 32;
            st.sfb[sf_index] = sf * 0x01010101u;
            // Each CTA starts on a multiple of 128 rows, including tail tiles.
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                size_t i = ((size_t(m0 / 128) * groups * 2 + g * 2 + h) * 128 + sf_index);
                st.sfa[h][sf_index] = m0 + tid < arg.m ? reinterpret_cast<const uint32_t *>(sfa)[i] : 0;
            }
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        for (int i = tid; i < local_n * 8; i += blockDim.x) {
            int row = (i / 64) * 8 + (i % 8);
            int k16 = (i / 8) % 8;
            int meta = rank * local_n + row;
            float slope = 0, offset = 0;
            uint2 lut{};
            if constexpr (P <= 2) lut = sh.lut[meta];
            else { slope = sh.slope[meta]; offset = sh.offset[meta]; }
            *reinterpret_cast<uint2 *>(st.b + swizzled(row, 8 * k16)) =
                    decode16<P>(&sh.raw[0][i], local_n * 8, slope, offset, lut);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        synchronize<Group>();
        if (rank == 0 && tid == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            int base = sh.tmem + 128 + (g & 1) * 16;
            copy_sf<Group>(base + 8, st.sfb);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                copy_sf<Group>(base + 4 * h, st.sfa[h]);
                mma<Group>(sh.tmem, operand(st.a + h * 32), operand(st.b + h * 32),
                           base + 4 * h, base + 8, g != 0 || h != 0);
            }
            commit<Group>(&sh.done[g & 1]);
        }
    }
    wait(&sh.done[(groups - 1) & 1], ((groups - 1) / 2) & 1);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

#endif  // architecture-specific mainloop

template<int Group> __global__ void slice_umma(MsGemm arg) {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM110_ALL)
    // nvcc -arch=sm_110a also emits generic compute_110 PTX. The UMMA ABI
    // targets Thor's architecture-specific cubin and requires its instructions.
    __trap();
#else
    extern __shared__ __align__(512) char memory[];
    auto &sh = *reinterpret_cast<Shared<Group> *>(memory);
    int tid = threadIdx.x;
    int rank = blockIdx.x % Group;
    int m0 = (blockIdx.y * Group + rank) * 128;
    int n0 = (blockIdx.x / Group) * 128;
    int groups = (arg.k + 127) / 128;
    if (tid < 2)
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(smem(&sh.done[tid])) : "memory");
    if (tid < 32) allocate<Group>(&sh.tmem);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    synchronize<Group>();

    // Uniform device dispatch; every specialization emits only P plane copies.
    switch (*arg.route >> 1) {
        case 1: mainloop<Group, 1>(arg, sh, m0, n0, rank, groups); break;
        case 2: mainloop<Group, 2>(arg, sh, m0, n0, rank, groups); break;
        case 3: mainloop<Group, 3>(arg, sh, m0, n0, rank, groups); break;
        default: mainloop<Group, 4>(arg, sh, m0, n0, rank, groups); break;
    }
    // Warps read 32 rows at a time from TMEM. Transpose in the retired
    // operand stages so adjacent lanes write adjacent output columns.
    // The 129-float pitch avoids bank conflicts in either access direction.
    auto scratch = reinterpret_cast<float (*)[129]>(sh.stage);
    for (int first = 0; first < 128; first += 32) {
        for (int col = (tid / 128) * 8; col < 32; col += (blockDim.x / 128) * 8) {
            float values[8];
            read8(sh.tmem + first + col + ((tid & 96) << 16), values);
            #pragma unroll
            for (int j = 0; j < 8; ++j) scratch[col + j][tid % 128] = values[j];
        }
        __syncthreads();
        for (int i = tid; i < 128 * 32; i += blockDim.x) {
            int row = m0 + i / 32;
            int n = n0 + first + i % 32;
            if (row < arg.m && n < arg.n) {
                size_t index = size_t(row) * arg.n + n;
                float value = scratch[i % 32][i / 32];
                if (arg.bias) value += __bfloat162float(static_cast<const __nv_bfloat16 *>(arg.bias)[n]);
                if (arg.residual) value += __bfloat162float(static_cast<const __nv_bfloat16 *>(arg.residual)[index]);
                static_cast<__nv_bfloat16 *>(arg.out)[index] = __float2bfloat16(value);
            }
        }
        __syncthreads();
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    synchronize<Group>();
    if (tid < 32) release<Group>(sh.tmem);
#endif
}
}  // namespace
}  // namespace emboquant::umma

int ms_launch_umma(const MsGemm &arg, cudaStream_t stream) {
    using namespace emboquant::umma;
    int ntiles = (arg.n + 127) / 128;
    constexpr int threads = 512;
    if (arg.cta_group == 2) {
        cudaLaunchAttribute attribute{};
        attribute.id = cudaLaunchAttributeClusterDimension;
        attribute.val.clusterDim = {2, 1, 1};
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(ntiles * 2, (arg.m + 255) / 256, 1);
        cfg.blockDim = dim3(threads);
        cfg.dynamicSmemBytes = sizeof(Shared<2>);
        cfg.stream = stream;
        cfg.attrs = &attribute;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, slice_umma<2>, arg);
    }
    cudaError_t err = cudaFuncSetAttribute(slice_umma<1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           sizeof(Shared<1>));
    if (err != cudaSuccess) return err;
    slice_umma<1><<<dim3(ntiles, (arg.m + 127) / 128), threads, sizeof(Shared<1>), stream>>>(arg);
    return cudaGetLastError();
}
