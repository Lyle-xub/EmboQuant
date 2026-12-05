// Token-major two-SM UMMA for model down projections. Each of Thor's ten
// clusters gets a consecutive interval of (output stripe, QG128 group) work.
// Only stripes that cross a worker boundary need a partial-output reduction.
#include "emboquant/persistent_umma.cuh"
#include "emboquant/register_fp4.cuh"

namespace {
namespace ps = emboquant::persistent;
namespace fp = emboquant::register_fp4;
using namespace emboquant::umma;
using ps::Bar;
using ps::Tx;
constexpr int workers = 10, width = 128, page_groups = 16, stages = 2;

bool supported(int m, int n, int k) {
    return (m >= 513 && m <= 544 && n == 2048 && k == 16384) ||
           (m == 287 && n == 4096 && k == 11008) ||
           (m == 149 && n == 2048 && (k == 6144 || k == 8192)) ||
           ((m == 256 || m == 512) && n == 1152 && k == 4304) ||
           (m == 261 && n == 1024 && k == 4096);
}

struct Maps { CUtensorMap x, sf; };

template<int Panels> struct Shared {
    struct alignas(1024) Stage {
        uint8_t x[Panels][128][64], w[2][64][64];
        uint32_t sf_x[Panels][2][128], sf_w[2][128];
    } ring[stages];
    // K16 correction operands occupy a 64B swizzle with a 32-element pitch.
    struct alignas(512) Page {
        __nv_bfloat16 sums[Panels][128][32], beta[64][32];
        uint16_t scale[width][page_groups];
    } page;
    uint64_t activation, retired;
    uint32_t tmem;
};

#if !defined(__CUDA_ARCH__) || defined(__CUDA_ARCH_FEAT_SM110_ALL)
template<int P, int Panels>
__device__ __forceinline__ void prepare_page(const MsGemm &g, typename Shared<Panels>::Page &page,
                                            int stripe, int rank, int groups, int first, int end) {
    const int worker = threadIdx.x - 96;
    constexpr float center = P == 1 ? 2.f : P == 2 ? 2.125f : P == 3 ? 2.03125f : 2.25f;
    for (int i = worker; i < width * page_groups; i += 128) {
        const int row = i / page_groups, j = i % page_groups, k = first + j;
        const size_t idx = size_t(stripe * width + row) * groups + k;
        const float scale = k < end ? float(static_cast<const half *>(g.scales)[idx]) : 0.f;
        const float high = P == 1 ? scale : scale * .5f;
        const float low = scale * (P == 2 ? .25f : P == 4 ? fp::w8_low_scale : .0625f);
        page.scale[row][j] = __nv_fp8x2_e4m3(make_float2(high, low)).__x;
        const int local = row - rank * 64;
        if (unsigned(local) < 64) {
            const float neg = k < end ? float(static_cast<const half *>(g.neg_sz)[idx]) : 0.f;
            page.beta[local][j ^ ((local & 6) * 4)] = __float2bfloat16_rn(fmaf(center, scale, neg));
        }
    }
    for (int i = worker; i < Panels * 128 * page_groups; i += 128) {
        const int panel = i / (128 * page_groups), row = i / page_groups % 128, j = i % page_groups;
        const int token = (panel * 2 + rank) * 128 + row, k = first + j;
        const float sum = token < g.m && k < end ? g.fp4_group_sums[size_t(token) * groups + k] : 0.f;
        page.sums[panel][row][j ^ ((row & 6) * 4)] = __float2bfloat16_rn(sum);
    }
    tma_fence_async_shared();
    __syncwarp();
}

__device__ __forceinline__ void correction(uint32_t d, uint64_t sums, uint64_t beta) {
    constexpr uint32_t desc = (1u << 4) | (1u << 7) | (1u << 10) | ((width / 8) << 17) | (2u << 27);
    asm volatile("{.reg .pred p; setp.eq.u32 p,0,0; tcgen05.mma.cta_group::2.kind::f16 "
                 "[%0],%1,%2,%3,{%4,%4,%4,%4,%4,%4,%4,%4},p;}"
                 :: "r"(d), "l"(sums), "l"(beta), "r"(desc), "r"(0u) : "memory");
}

template<int P, int Panels>
__device__ void stripe_slice(const MsGemm &g, const Maps &maps, Shared<Panels> &sh,
                             int stripe, int first, int end, int groups, int &ticket) {
    const int tid = threadIdx.x, role = tid / 32, rank = blockIdx.x & 1;
    const int count = end - first, n0 = stripe * width;
    for (int j = 0; j < count; j += stages, ++ticket) {
        const int active = min(stages, count - j), phase = ticket & 1;
        if (j % page_groups == 0) {
            if (role >= 3 && role < 7)
                prepare_page<P,Panels>(g, sh.page, stripe, rank, groups, first + j, end);
            __syncthreads();
        }
        // Each rank owns its transaction barrier. The cluster rendezvous
        // below makes both ranks' activation, weight and scale tiles visible.
        if (!tid)
            Tx::arrive_and_expect_tx(&sh.activation, active * (sizeof(sh.ring[0].x) + sizeof(sh.ring[0].sf_x)));
#pragma unroll
        for (int z = 0; z < stages; ++z) {
            if (z >= active) break;
            const int kg = first + j + z;
            auto &st = sh.ring[z];
            if (!tid) {
#pragma unroll
                for (int p = 0; p < Panels; ++p) {
                    const int token_tile = 2 * p + rank;
                    tma_load_2d(&maps.x, st.x[p], &sh.activation, kg * 64, token_tile * 128);
                    tma_load_2d(&maps.sf, st.sf_x[p], &sh.activation, kg * 256, token_tile);
                }
            } else if (role == 7) {
#pragma unroll
                for (int r = tid & 31; r < width; r += 32) {
                    const uint16_t pair = sh.page.scale[r][(j + z) % page_groups];
                    const int code = (r % 32) * 4 + r / 32;
                    st.sf_w[0][code] = __byte_perm(pair, 0, 0x0000);
                    if constexpr (P > 1) st.sf_w[1][code] = __byte_perm(pair, 0, 0x1111);
                }
            } else if (role >= 8) {
                const int tile = role - 8;
                const size_t offset = (size_t(n0 / 8 + rank * 8 + tile) * groups + kg) * 64;
                const size_t stride = size_t((emboquant::effective_plane_rows(g.n, g.plane_rows) + 7) / 8) * groups * 64;
                const auto *src = static_cast<const uint32_t *>(g.planes) + offset;
                fp::unpack<P,true,false,false,true>(st, src, stride, true, tile, {});
            }
        }
        tma_fence_async_shared();
        Bar::wait(&sh.activation, phase);
        synchronize<2>();
        tcgen05_fence_after_thread_sync();
        if (tid == 32 && !rank) {
            constexpr int terms = P == 1 ? 1 : 2;
            const uint32_t sf = sh.tmem + Panels * width;
#pragma unroll
            for (int z = 0; z < stages; ++z) {
                if (z >= active) break;
                auto &st = sh.ring[z];
#pragma unroll
                for (int t = 0; t < terms; ++t) tcgen05_cp_scale<2>(sf + 4 * t, st.sf_w[t]);
#pragma unroll
                for (int p = 0; p < Panels; ++p) {
                    const uint32_t d = sh.tmem + p * width;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        tcgen05_cp_scale<2>(sf + 8, st.sf_x[p][h]);
#pragma unroll
                        for (int t = 0; t < terms; ++t)
                            tcgen05_mma_mxf4nvf4<width,16,true,2,false,(P > 1)>(d,
                                tcgen05_smem_desc<64>(st.x[p][0] + h * 32),
                                tcgen05_smem_desc<64>(st.w[t][0] + h * 32),
                                sf + 8, sf + 4 * t, 0, j || z || h || t);
                    }
                    if ((j + z + 1) % page_groups == 0 || j + z + 1 == count)
                        correction(d, tcgen05_smem_desc<64>(sh.page.sums[p]),
                                      tcgen05_smem_desc<64>(sh.page.beta));
                }
            }
            commit<2>(&sh.retired);
        }
        Bar::wait(&sh.retired, phase);
        tcgen05_fence_after_thread_sync();
        // All threads must observe this generation before the faster rank
        // can publish another K batch or recycle the page in shared memory.
        synchronize<2>();
    }
    const bool whole = first == 0 && end == groups;
    const int slot = 2 * (blockIdx.x / 2) + (first > 0);
    for (int p = 0; p < Panels; ++p) {
        const int row = (p * 2 + rank) * 128 + tid % 128;
        for (int col = (tid / 128) * 8; col < width; col += 32) {
            uint32_t v[8];
            tcgen05_ld_32x32b_x8(sh.tmem + p * width + col + ((tid & 96) << 16), v);
            tcgen05_wait_ld();
            if (row < g.m) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float value = __uint_as_float(v[i]);
                    if (whole) {
                        const int c = n0 + col + i;
                        const size_t idx = size_t(row) * g.n + c;
                        if (g.bias) value += float(static_cast<const __nv_bfloat16 *>(g.bias)[c]);
                        if (g.residual) value += float(static_cast<const __nv_bfloat16 *>(g.residual)[idx]);
                        static_cast<__nv_bfloat16 *>(g.out)[idx] = __float2bfloat16_rn(value);
                    } else {
                        static_cast<float *>(g.workspace)[(size_t(slot) * g.m + row) * width + col + i] = value;
                    }
                }
            }
        }
    }
    tcgen05_fence_before_thread_sync();
    synchronize<2>();
}
#endif

template<int Panels>
__global__ void down_kernel(const __grid_constant__ Maps maps, const __grid_constant__ MsGemm g) {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM110_ALL)
    __trap();
#else
    extern __shared__ __align__(1024) unsigned char storage[];
    auto &sh = *reinterpret_cast<Shared<Panels> *>(storage);
    constexpr int cols = static_next_power_of_2(Panels * width + 12);
    if (!threadIdx.x) {
        Bar::init(&sh.activation, 1);
        Bar::init(&sh.retired, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (threadIdx.x < 32) tcgen05_alloc<cols,2>(smem(&sh.tmem));
    synchronize<2>();
    const int worker = blockIdx.x / 2, groups = (g.k + 127) / 128;
    const int tasks = (g.n / width) * groups, end = (worker + 1) * tasks / workers;
    const int prefix = *g.route >> 1;
    int ticket = 0;
    for (int at = worker * tasks / workers; at < end;) {
        const int stripe = at / groups, bound = min(end, (stripe + 1) * groups);
        const int first = at - stripe * groups, last = bound - stripe * groups;
        switch (prefix) {
        case 1: stripe_slice<1>(g,maps,sh,stripe,first,last,groups,ticket); break;
        case 2: stripe_slice<2>(g,maps,sh,stripe,first,last,groups,ticket); break;
        case 3: stripe_slice<3>(g,maps,sh,stripe,first,last,groups,ticket); break;
        default: stripe_slice<4>(g,maps,sh,stripe,first,last,groups,ticket);
        }
        at = bound;
    }
    if (threadIdx.x < 32) tcgen05_dealloc<cols,2>(sh.tmem);
#endif
}

__global__ void reduce_down(const __grid_constant__ MsGemm g) {
    const int stripe = blockIdx.y, groups = (g.k + 127) / 128;
    const int total = g.n / width * groups, start = stripe * groups;
    const int first = ((start + 1) * workers - 1) / total;
    const int last = ((start + groups) * workers - 1) / total;
    if (first == last) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x, row = i / width;
    if (row >= g.m) return;
    float sum = 0;
    for (int w = first; w <= last; ++w) {
        const int slot = 2 * w + (w * total / workers > start);
        sum += static_cast<const float *>(g.workspace)[size_t(slot) * g.m * width + i];
    }
    const int c = stripe * width + i % width;
    const size_t idx = size_t(row) * g.n + c;
    if (g.bias) sum += float(static_cast<const __nv_bfloat16 *>(g.bias)[c]);
    if (g.residual) sum += float(static_cast<const __nv_bfloat16 *>(g.residual)[idx]);
    static_cast<__nv_bfloat16 *>(g.out)[idx] = __float2bfloat16_rn(sum);
}

template<int Panels>
int launch(const MsGemm &g, const Maps &maps, cudaStream_t stream) {
    constexpr size_t bytes = sizeof(Shared<Panels>);
    static_assert(bytes <= 227 * 1024);
    auto fn = down_kernel<Panels>;
    auto rc = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (rc != cudaSuccess) return rc;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {2,1,1};
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = workers * 2;
    cfg.blockDim = 512;
    cfg.dynamicSmemBytes = bytes;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    cfg.stream = stream;
    return cudaLaunchKernelEx(&cfg, fn, maps, g);
}
} // namespace

uint64_t ms_down_workspace(int m, int n, int k) {
    return supported(m,n,k) ? uint64_t(2 * workers) * m * width * sizeof(float) : 0;
}

int ms_launch_down_stream_k(const MsGemm &g, cudaStream_t stream) {
    if (g.cta_group != 2 || !supported(g.m,g.n,g.k)) return cudaErrorNotSupported;
    if (!g.workspace || (reinterpret_cast<uintptr_t>(g.workspace) & 3u) ||
        g.workspace_bytes < ms_down_workspace(g.m,g.n,g.k)) return cudaErrorInvalidValue;
    const int groups = (g.k + 127) / 128;
    Maps maps{};
    if (ps::encode(maps.x, g.fp4, CU_TENSOR_MAP_DATA_TYPE_UINT8, groups * 64, g.m, groups * 64,
                   64, 128, CU_TENSOR_MAP_SWIZZLE_64B) != CUDA_SUCCESS ||
        ps::encode(maps.sf, g.sfa, CU_TENSOR_MAP_DATA_TYPE_UINT32, groups * 256, (g.m + 127) / 128,
                   groups * 1024, 256, 1) != CUDA_SUCCESS) return cudaErrorInvalidValue;
    const int rc = g.m <= 256 ? launch<1>(g,maps,stream) : g.m <= 512 ? launch<2>(g,maps,stream)
                                                                       : launch<3>(g,maps,stream);
    if (rc != cudaSuccess) return rc;
    reduce_down<<<dim3((g.m * width + 255) / 256, g.n / width),256,0,stream>>>(g);
    return cudaGetLastError();
}
