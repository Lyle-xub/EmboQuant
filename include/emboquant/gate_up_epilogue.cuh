#pragma once

#include "emboquant/hadamard_block.cuh"
#include "emboquant/precision_router.cuh"
#include "../../third_party/flashrt/quantize/producer_nvfp4.cuh"
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <humming/utils/ptx/tcgen05.cuh>

namespace emboquant::gate_up {

// A token-major 2-SM instruction covers 256 columns. Each CTA owns the full
// intermediate QG128 group for each of its 128 token rows. Reuse the retired
// mainloop storage to transpose the epilogue's block-major fragments.
struct Tile {
    uint2 packed[128][8];
    float sum[8][128];
    float2 warp[32];
    int last;
};

struct Output {
    uint8_t *fp4, *sfa;
    float *group_sums;
    const float *thresholds;
    const int *forced;
    int *route;
    float2 *summaries;
    int min_bits, mode, hadamard_block;
    const float *crest_weight;
    __nv_bfloat16 *values;
};

#if !defined(__CUDA_ARCH__) || defined(__CUDA_ARCH_FEAT_SM110_ALL)
__device__ __forceinline__ float2 reduce(float squares, float peak, Tile &tile) {
    for (int d = 16; d; d >>= 1)
        squares += __shfl_down_sync(0xffffffff, squares, d);
    peak = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(peak)));
    if (!(threadIdx.x & 31)) tile.warp[threadIdx.x / 32] = make_float2(squares, peak);
    __syncthreads();
    float2 v{};
    if (threadIdx.x < 32) {
        v = threadIdx.x < blockDim.x / 32 ? tile.warp[threadIdx.x] : make_float2(0, 0);
        for (int d = 16; d; d >>= 1)
            v.x += __shfl_down_sync(0xffffffff, v.x, d);
        v.y = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(v.y)));
    }
    return v;
}

__device__ __forceinline__ float activate(float x, float up, int mode) {
    if (mode == 5) return (x / (1.f + expf(-x))) * up;
    const float z = 0.7978845608028654f * x * fmaf(0.044715f, x * x, 1.f);
    return ((.5f * x) * (1.f + tanhf(z))) * up;
}

__device__ __forceinline__ void finish(const MsGemm &g, const Output &out, Tile &tile, float squares, float peak) {
    const int tid = threadIdx.x, width = g.n / 2;
    const float2 part = reduce(squares, peak, tile);
    const int count = gridDim.x;
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> arrived(
        *reinterpret_cast<unsigned *>(out.summaries + count));
    if (!tid) {
        out.summaries[blockIdx.x] = part;
        tile.last = arrived.fetch_add(1, cuda::memory_order_acq_rel) == unsigned(count - 1);
    }
    __syncthreads();
    if (!tile.last) return;
    float total = 0.f, largest = 0.f;
    for (int i = tid; i < count; i += blockDim.x) {
        const float2 v = out.summaries[i];
        total += v.x;
        largest = fmaxf(largest, v.y);
    }
    const float2 all = reduce(total, largest, tile);
    if (!tid) {
        const float rms = sqrtf(all.x / (float(g.m) * width));
        *out.route = select_precision(rms, all.y, out.thresholds, out.forced, out.min_bits, out.crest_weight);
        arrived.store(0, cuda::memory_order_release);
    }
}

__device__ __forceinline__ void drain(const MsGemm &g, const Output &out, Tile &tile,
                                      uint32_t tmem, int first_row, int first_col) {
    const int tid = threadIdx.x, width = g.n / 2, group = first_col / 256;
    float squares = 0.f, peak = 0.f;
    const int ep_threads = (blockDim.x / 128) * 128;
    for (int frag = tid; tid < ep_threads && frag < 8 * 128; frag += ep_threads) {
        const int row = frag % 128, block = frag / 128, channel = block * 16;
        // The bank is encoded [64 gate,64 up] for each physical 128-row stripe.
        const int col = (block / 4) * 128 + (block % 4) * 16;
        const uint32_t base = tmem + col + ((tid & 96) << 16);
        uint32_t gate[16], up[16];
        ::tcgen05_ld_32x32b_x8(base, gate);
        ::tcgen05_ld_32x32b_x8(base + 8, gate + 8);
        ::tcgen05_ld_32x32b_x8(base + 64, up);
        ::tcgen05_ld_32x32b_x8(base + 72, up + 8);
        ::tcgen05_wait_ld();
        float v_reg[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            // Preserve the model's BF16 projection boundary in registers.
            float a = __uint_as_float(gate[j]), b = __uint_as_float(up[j]);
            if (g.bias) {
                const auto *bias = static_cast<const __nv_bfloat16 *>(g.bias) + first_col / 2 + channel;
                a += float(bias[j]);
                b += float(bias[j + width]);
            }
            v_reg[j] = activate(float(__float2bfloat16_rn(a)), float(__float2bfloat16_rn(b)), out.mode);
        }
        if (out.hadamard_block == 16)
            emboquant::hadamard::fwht16_thread(v_reg);
        float maximum = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float v = v_reg[j];
            gate[j] = __float_as_uint(v);
            maximum = fmaxf(maximum, fabsf(v));
            if (row + first_row < g.m) {
                squares = fmaf(v, v, squares);
                if (out.values)
                    out.values[size_t(row + first_row) * width + first_col / 2 + channel + j] = __float2bfloat16_rn(v);
            }
        }
        const __nv_fp8_e4m3 sf(maximum ? fmaxf(maximum / 6.f, 0x1p-9f) : 0.f);
        const float scale = float(sf), inv = maximum ? __frcp_rn(scale) : 0.f;
        uint2 bytes{};
        float sum = 0.f;
#pragma unroll
        for (int word = 0; word < 2; ++word) {
            uint32_t packed = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = word * 8 + j * 2;
                packed |= emboquant::fp4_pair(__uint_as_float(gate[i]) * inv,
                                              __uint_as_float(gate[i + 1]) * inv) << (j * 8);
            }
            sum += (flash_rt::fp4::twice_sum4(packed) + flash_rt::fp4::twice_sum4(packed >> 16)) * (.5f * scale);
            if (!word) bytes.x = packed;
            else bytes.y = packed;
        }
        tile.packed[row][block] = bytes;
        tile.sum[block][row] = sum;
        if (row + first_row < g.m) {
            out.sfa[emboquant::sfa_offset(first_row + row, group * 8 + channel / 16, width)] = sf.__x;
            peak = fmaxf(peak, maximum);
        }
    }
    __syncthreads();
    for (int i = tid; i < 128 * 8; i += blockDim.x) {
        const int row = first_row + i / 8;
        if (row < g.m)
            reinterpret_cast<uint2 *>(out.fp4)[size_t(row) * (width / 16) + group * 8 + i % 8] =
                tile.packed[i / 8][i % 8];
    }
    if (tid < 128 && first_row + tid < g.m) {
        float total = 0.f;
#pragma unroll
        for (int b = 0; b < 8; ++b) total += tile.sum[b][tid];
        out.group_sums[size_t(first_row + tid) * (width / 128) + group] = total;
    }
    finish(g, out, tile, squares, peak);
}
#endif
} // namespace emboquant::gate_up
