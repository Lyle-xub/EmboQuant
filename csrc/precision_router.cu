#include "emboquant/api.h"
#include "emboquant/common.cuh"
#include "emboquant/hadamard_block.cuh"
#include "emboquant/precision_router.cuh"
#include "../third_party/flashrt/quantize/producer_nvfp4.cuh"

#include <cuda/atomic>
#include <cuda_bf16.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <type_traits>

namespace {

using bf16 = __nv_bfloat16;
constexpr int threads = 256;
constexpr int warps = threads / 32;
constexpr int cache_columns = 11264;  // Fits in the default per-block SMEM budget.

__device__ float read_bf16(const void* ptr, size_t i) {
    return __bfloat162float(static_cast<const bf16*>(ptr)[i]);
}

template<bool Max>
__device__ float block_reduce(float x, float* warp_values) {
    for (int delta = 16; delta; delta /= 2) {
        float other = __shfl_xor_sync(0xffffffff, x, delta);
        x = Max ? fmaxf(x, other) : x + other;
    }
    const int lane = threadIdx.x % 32;
    if (lane == 0) warp_values[threadIdx.x / 32] = x;
    __syncthreads();
    if (threadIdx.x < 32) {
        x = lane < warps ? warp_values[lane] : 0.f;
        for (int delta = warps / 2; delta; delta /= 2) {
            float other = __shfl_xor_sync(0xffffffff, x, delta);
            x = Max ? fmaxf(x, other) : x + other;
        }
        if (lane == 0) warp_values[0] = x;
    }
    __syncthreads();
    float result = warp_values[0];
    __syncthreads();  // All readers are finished before the next reduction.
    return result;
}

__device__ __forceinline__ float silu_bf16(float x) {
    return float(__float2bfloat16_rn(x / (1.f + expf(-x))));
}

__device__ float transform(const MsProducer& a, float x, size_t i, int col,
                           size_t mod_base, float mean, float inv_std) {
    switch (a.mode) {
    case 1:
    case 2:
    case 3: {
        float y = (x - mean) * inv_std;
        if (a.weight) y *= read_bf16(a.weight, col);
        if (a.bias) y += read_bf16(a.bias, col);
        if (a.mode == 3) {
            y = fmaf(y, 1.f + read_bf16(a.mod_scale, mod_base + col),
                     read_bf16(a.shift, mod_base + col));
        }
        return y;
    }
    case 4:
    case 6: {
        float y = x * (0.5f * erfcf(-x * 0.7071067811865475f));
        return a.mode == 4 ? y * read_bf16(a.aux, i) : y;
    }
    case 5:
        return (x / (1.f + expf(-x))) * read_bf16(a.aux, i);
    case 10:
        return (x / (1.f + expf(-x))) * read_bf16(a.x, i + (col & ~63) + 64);
    case 7:
    case 8: {
        // Gemma and SigLIP checkpoints use the tanh approximation.
        float z = 0.7978845608028654f * x * fmaf(0.044715f, x * x, 1.f);
        float y = (0.5f * x) * (1.f + tanhf(z));
        return a.mode == 7 ? y * read_bf16(a.aux, i) : y;
    }
    case 11: {
        float z = 0.7978845608028654f * x * fmaf(0.044715f, x * x, 1.f);
        float y = (0.5f * x) * (1.f + tanhf(z));
        return y * read_bf16(a.x, i + (col & ~63) + 64);
    }
    case 9:
        return silu_bf16(x);
    default:
        return x;
    }
}

template<bool Siglip>
__device__ __forceinline__ void store_fp4_sum(float *dst, int row, int group, int groups, float value) {
    if constexpr (Siglip)
        reinterpret_cast<bf16*>(dst)[row * 16 + (group ^ ((row & 4) * 2))] = __float2bfloat16_rn(value);
    else
        dst[size_t(row) * groups + group] = value;
}

// Four input values form one lane's K4 word in the consumer's MMA fragment.
template<int Layout = -1, bool IntegerWarpSum = false>
__device__ __forceinline__ void store_mma_word(const MsProducer& a, int r, int word, int k_pad,
                                                const float (&y)[4], float inv) {
    const int layout = Layout < 0 ? a.fp8_layout : Layout;
    const int c = word * 4;
    uint32_t packed;
    int sum_q = 0;
    float sum = 0.f;
    static_assert(!IntegerWarpSum || Layout == 4);
    if (layout >= 2) {
        int q[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) q[j] = max(-127, min(127, __float2int_rn(y[j] * inv)));
        packed = __byte_perm(__byte_perm(q[0], q[1], 0x0040),
                             __byte_perm(q[2], q[3], 0x0040), 0x5410);
        if constexpr (IntegerWarpSum) sum_q = q[0] + q[1] + q[2] + q[3];
        else sum = float(q[0] + q[1] + q[2] + q[3]);
    } else {
        uint16_t lo = emboquant::fp8_pair(y[0] * inv, y[1] * inv);
        uint16_t hi = emboquant::fp8_pair(y[2] * inv, y[3] * inv);
        packed = lo | (uint32_t(hi) << 16);
        if (a.fp8_group_sums) {
            __half2 v0 = __nv_cvt_fp8x2_to_halfraw2(lo, __NV_E4M3);
            __half2 v1 = __nv_cvt_fp8x2_to_halfraw2(hi, __NV_E4M3);
            sum = (__low2float(v0) + __high2float(v0)) +
                  (__low2float(v1) + __high2float(v1));
        }
    }
    size_t dst = size_t(r) * (k_pad / 4) + word;
    if (layout == 4 || layout == 5) {
        // Transpose the four K4 words in each lane quartet. With
        // this activation order each plane word gives four packed
        // groups of four INT8 values using only shifts and masks.
        uint32_t peer = __shfl_xor_sync(0xffffffff, packed, 1);
        packed = (word & 1) ? __byte_perm(peer, packed, 0x7351)
                            : __byte_perm(packed, peer, 0x6240);
        peer = __shfl_xor_sync(0xffffffff, packed, 2);
        packed = (word & 2) ? __byte_perm(peer, packed, 0x7632)
                            : __byte_perm(packed, peer, 0x5410);
    }
    if (layout == 1 || layout == 2 || layout == 4) {
        int physical_c;
        if (layout == 4) {
            physical_c = c / 64 * 64 + (word & 2) * 16 + (word & 1) * 16 + (c % 64 / 16) * 4;
        } else {
            uint32_t peer = __shfl_xor_sync(0xffffffff, packed, 1);
            if (word & 1) packed = __byte_perm(peer, packed, 0x7531);
            else packed = __byte_perm(packed, peer, 0x6420);
            physical_c = c / 32 * 32 + (c % 32 / 8) * 4 + (word & 1) * 16;
        }
        dst = emboquant::fp8_fragment_word(r, physical_c, k_pad);
    }
    if (Layout == 4 || a.fp8_group_sums) {
        if constexpr (IntegerWarpSum)
            sum = float(__reduce_add_sync(0xffffffffu, sum_q));
        else
            for (int d = 16; d; d /= 2)
                sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (threadIdx.x % 32 == 0)
            static_cast<float*>(a.fp8_group_sums)[size_t(r) * (k_pad / 128) + c / 128] = sum;
    }
    static_cast<uint32_t*>(a.fp8)[dst] = packed;
}

template<int HB>
__device__ __forceinline__ void apply_quad_static(float (&x)[4], int lane, int runtime_block, unsigned mask = 0xffffffffu) {
    if constexpr (HB == 16) {
        emboquant::hadamard::fwht_lanes<16, 4>(x, lane, mask);
    } else if constexpr (HB != 0) {
        emboquant::hadamard::apply_quad(x, lane, runtime_block, mask);
    }
}

template<int HB>
__device__ __forceinline__ void apply_oct_static(float (&x)[8], int lane, int runtime_block, unsigned mask = 0xffffffffu) {
    if constexpr (HB == 16) {
        emboquant::hadamard::fwht_lanes<16, 8>(x, lane, mask);
    } else if constexpr (HB != 0) {
        emboquant::hadamard::apply_oct(x, lane, runtime_block, mask);
    }
}

// One CTA owns an entire row. The last arriving CTA reduces row statistics
// and publishes one routing decision after all device writes, in this launch.
template<bool Cache, bool Siglip = false>
__global__ void produce(MsProducer a) {
    extern __shared__ float row[];
    __shared__ float warp_values[warps];
    __shared__ int is_last;
    const int tid = threadIdx.x;
    const int r = blockIdx.x;
    const int k_pad = (a.k + 127) / 128 * 128;
    if (r >= a.m) {
        // Only the swizzled launch rounds M to an integral MMA fragment.
        for (int w = tid; w < k_pad / 4; w += threads)
            static_cast<uint32_t*>(a.fp8)[emboquant::fp8_fragment_word(r, 4 * w, k_pad)] = 0;
        return;
    }
    if constexpr (Siglip) {
        // The correction MMA reads all 16 columns, including on arena reuse.
        if (tid < 7)
            store_fp4_sum<true>(a.fp4_group_sums, r, 9 + tid, 16, 0.f);
    }
    const size_t base = size_t(r) * a.k;
    const size_t input_base = size_t(r) * (a.x_stride ? a.x_stride : a.k);
    const size_t aux_base = size_t(r) * (a.aux_stride ? a.aux_stride : a.k);
    const size_t mod_base = a.mod_rows == 1 ? 0 : base;
    const bool norm = a.mode >= 1 && a.mode <= 3;
    float mean = 0.f;
    float inv_std = 1.f;

    const bool interleaved = a.mode == 10 || a.mode == 11;
    if (Cache || norm) {
        float sum = 0.f;
        for (int c = tid; c < a.k; c += threads) {
            float x = read_bf16(a.x, input_base + (interleaved ? (c + (c & ~63)) : c));
            if (Cache) row[c] = x;
            if (a.mode >= 2 && norm) sum += x;
        }
        if (a.mode >= 2 && norm) mean = block_reduce<false>(sum, warp_values) / a.k;
        if (norm) {
            float variance = 0.f;
            for (int c = tid; c < a.k; c += threads) {
                float x = (Cache ? row[c] : read_bf16(a.x, input_base + (interleaved ? (c + (c & ~63)) : c))) - mean;
                variance = fmaf(x, x, variance);
            }
            inv_std = rsqrtf(block_reduce<false>(variance, warp_values) / a.k + a.eps);
        }
    }

    float squares = 0.f, peak = 0.f;
    if (a.hadamard_block && Cache) {
        for (int c = tid; c < a.k; c += threads) {
            float x = row[c];
            row[c] = transform(a, x, (interleaved ? input_base : aux_base) + c, c, mod_base, mean, inv_std);
        }
        __syncthreads();
        for (int word = tid; word < k_pad / 4; word += threads) {
            const int c = word * 4;
            float y[4]{};
            if (c < a.k) {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (c + j < a.k) y[j] = row[c + j];
            }
            emboquant::hadamard::apply_quad(y, tid & 31, a.hadamard_block);
            if (c < a.k) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (c + j < a.k) {
                        row[c + j] = y[j];
                        if (a.value_out) static_cast<bf16*>(a.value_out)[base + c + j] = __float2bfloat16(y[j]);
                        if (a.gate_out) static_cast<bf16*>(a.gate_out)[base + c + j] =
                            static_cast<const bf16*>(a.gate)[mod_base + c + j];
                        squares = fmaf(y[j], y[j], squares);
                        peak = fmaxf(peak, fabsf(y[j]));
                    }
                }
            }
        }
        __syncthreads();
    } else if (a.hadamard_block) {
        for (int word = tid; word < k_pad / 4; word += threads) {
            const int c = word * 4;
            float y[4]{};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (c + j < a.k) {
                    const int col_j = c + j;
                    y[j] = transform(a, read_bf16(a.x, input_base + (interleaved ? (col_j + (col_j & ~63)) : col_j)),
                                     (interleaved ? input_base : aux_base) + col_j, col_j, mod_base, mean, inv_std);
                }
            }
            emboquant::hadamard::apply_quad(y, tid & 31, a.hadamard_block);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (c + j < a.k) {
                    if (a.value_out) static_cast<bf16*>(a.value_out)[base + c + j] = __float2bfloat16(y[j]);
                    if (a.gate_out) static_cast<bf16*>(a.gate_out)[base + c + j] =
                        static_cast<const bf16*>(a.gate)[mod_base + c + j];
                    squares = fmaf(y[j], y[j], squares);
                    peak = fmaxf(peak, fabsf(y[j]));
                }
            }
        }
    } else {
        for (int c = tid; c < a.k; c += threads) {
            float x = Cache ? row[c] : read_bf16(a.x, input_base + (interleaved ? (c + (c & ~63)) : c));
            float y = transform(a, x, (interleaved ? input_base : aux_base) + c, c, mod_base, mean, inv_std);
            if (Cache) row[c] = y;
            if (a.value_out) static_cast<bf16*>(a.value_out)[base + c] = __float2bfloat16(y);
            if (a.gate_out) static_cast<bf16*>(a.gate_out)[base + c] =
                static_cast<const bf16*>(a.gate)[mod_base + c];
            squares = fmaf(y, y, squares);
            peak = fmaxf(peak, fabsf(y));
        }
    }
    squares = block_reduce<false>(squares, warp_values);
    peak = block_reduce<true>(peak, warp_values);
    float scale = peak > 0.f ? fmaxf(peak / (a.fp8_layout >= 2 ? 127.f : 448.f), 1.17549435e-38f) : 1.f;
    if (tid == 0 && a.row_scale) static_cast<float*>(a.row_scale)[r] = scale;
    const float inv = 1.f / scale;
    // Each warp quantizes one 128-element group. Four adjacent lanes share
    // an NVFP4 scale. The full warp also obtains the exact sum of FP8 codes.
    if (Cache && !a.fp8 && (reinterpret_cast<uintptr_t>(a.fp4) & 7) == 0) {
        for (int block = tid; block < k_pad / 16; block += threads) {
            auto *packed = static_cast<uint8_t*>(a.fp4), *sf = static_cast<uint8_t*>(a.sfa);
            if (a.fp4_group_sums) {
                float sum = flash_rt::fp4::pack_producer_block<true>(row, a.k, r, block, k_pad, packed, sf);
                // Kpad is a multiple of 128, so every active 8-lane subgroup is complete.
                const unsigned subgroup = 0xffu << (tid & 24);
                #pragma unroll
                for (int delta = 4; delta; delta /= 2)
                    sum += __shfl_xor_sync(subgroup, sum, delta, 8);
                if ((block & 7) == 0)
                    store_fp4_sum<Siglip>(a.fp4_group_sums, r, block / 8, k_pad / 128, sum);
            } else {
                flash_rt::fp4::pack_producer_block(row, a.k, r, block, k_pad, packed, sf);
            }
        }
    } else for (int word = tid; word < k_pad / 4; word += threads) {
        const int c = word * 4;
        float y[4] = {};
#pragma unroll
        for (int i = 0; i != 4; ++i) {
            if (c + i < a.k) {
                const int col_i = c + i;
                y[i] = Cache ? row[col_i] :
                    transform(a, read_bf16(a.x, input_base + (interleaved ? (col_i + (col_i & ~63)) : col_i)),
                              (interleaved ? input_base : aux_base) + col_i,
                              col_i, mod_base, mean, inv_std);
            }
        }
        if (!Cache && a.hadamard_block)
            emboquant::hadamard::apply_quad(y, tid & 31, a.hadamard_block);
        if (a.fp8) {
            store_mma_word(a, r, word, k_pad, y, inv);
        }
        if (a.fp4) {
            float amax = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
#pragma unroll
            for (int d = 2; d; d /= 2)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, d, 4));
            __nv_fp8_e4m3 sf(amax > 0.f ? fmaxf(amax / 6.f, 1.f / 512.f) : 0.f);
            if ((word & 3) == 0)
                static_cast<uint8_t*>(a.sfa)[emboquant::sfa_offset(r, c / 16, k_pad)] = sf.__x;
            const float inv_sf = amax > 0.f ? 1.f / float(sf) : 0.f;
            uint32_t lo = emboquant::fp4_pair(y[0] * inv_sf, y[1] * inv_sf);
            uint32_t hi = emboquant::fp4_pair(y[2] * inv_sf, y[3] * inv_sf);
            uint32_t packed = lo | (hi << 8);
            static_cast<uint16_t*>(a.fp4)[size_t(r) * (k_pad / 4) + word] = packed;
            if (a.fp4_group_sums) {
                float sum = flash_rt::fp4::twice_sum4(packed) * (0.5f * float(sf));
                #pragma unroll
                for (int delta = 16; delta; delta /= 2)
                    sum += __shfl_down_sync(0xffffffffu, sum, delta);
                if ((word & 31) == 0)
                    store_fp4_sum<Siglip>(a.fp4_group_sums, r, word / 32, k_pad / 128, sum);
            }
        }
    }

    // An acq_rel RMW chain carries every preceding row's summary to the last
    // CTA, whose block barrier then makes those summaries visible to all lanes.
    auto* summaries = static_cast<float2*>(a.workspace);
    unsigned* count = reinterpret_cast<unsigned*>(summaries + a.m);
    if (tid == 0) {
        summaries[r] = make_float2(squares, peak);
        cuda::atomic_ref<unsigned, cuda::thread_scope_device> arrived(*count);
        is_last = arrived.fetch_add(1, cuda::memory_order_acq_rel) == unsigned(a.m - 1);
    }
    __syncthreads();
    if (!is_last) return;
    squares = 0.f;
    peak = 0.f;
    for (int i = tid; i < a.m; i += threads) {
        float2 s = summaries[i];
        squares += s.x;
        peak = fmaxf(peak, s.y);
    }
    squares = block_reduce<false>(squares, warp_values);
    peak = block_reduce<true>(peak, warp_values);
    if (tid == 0) {
        float rms = sqrtf(squares / (float(a.m) * a.k));
        *a.route = emboquant::select_precision(rms, peak, a.thresholds, a.forced_bits, a.min_bits, a.crest_weight);
        cuda::atomic_ref<unsigned, cuda::thread_scope_device>(*count).store(0, cuda::memory_order_release);
    }
}
// Four adjacent lanes own one SFA block and one warp owns one affine group.
// A normalized row keeps its input in registers until its moments are known.
// Independent activation tiles may split long gated rows over several CTAs.
template<int Iterations, bool Norm, int HB = 0>
__global__ void model_fp4(MsProducer a, bool packed_sums) {
    constexpr int tile = 4 * threads * Iterations;
    __shared__ float warp_values[warps];
    __shared__ int is_last;
    const int row = blockIdx.x;
    const int base = tile * blockIdx.y + 4 * threadIdx.x;
    const int kpad = (a.k + 127) / 128 * 128;
    const size_t xbase = size_t(row) * a.x_stride;
    const size_t auxbase = size_t(row) * a.aux_stride;
    float4 values[Iterations];
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < Iterations; ++i) {
        const int col = base + i * threads * 4;
        float4 v{};
        if (col < a.k) {
            uint2 pair = *reinterpret_cast<const uint2*>(static_cast<const bf16*>(a.x) + xbase + col);
            const float2 lo = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&pair.x));
            const float2 hi = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&pair.y));
            v = make_float4(lo.x, lo.y, hi.x, hi.y);
            if constexpr (Norm) sum += (v.x + v.y) + (v.z + v.w);
        }
        values[i] = v;
    }
    float mean = 0.f, inv_std = 1.f;
    if constexpr (Norm) {
        if (a.mode == 2) mean = block_reduce<false>(sum, warp_values) / a.k;
        float variance = 0.f;
        #pragma unroll
        for (int i = 0; i < Iterations; ++i) {
            if (base + i * threads * 4 < a.k) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float d = reinterpret_cast<float*>(&values[i])[j] - mean;
                    variance = fmaf(d, d, variance);
                }
            }
        }
        inv_std = rsqrtf(block_reduce<false>(variance, warp_values) / a.k + a.eps);
    }
    float squares = 0.f, peak = 0.f;
    #pragma unroll
    for (int i = 0; i < Iterations; ++i) {
        const int col = base + i * threads * 4;
        if (col < kpad) {
            float4 v = values[i];
            if (col < a.k) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float &y = reinterpret_cast<float*>(&v)[j];
                    y = transform(a, y, auxbase + col + j, col + j, 0, mean, inv_std);
                }
            }
            if constexpr (HB != 0)
                apply_quad_static<HB>(reinterpret_cast<float(&)[4]>(v), threadIdx.x & 31, a.hadamard_block);
            if (col < a.k) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float y = reinterpret_cast<const float*>(&v)[j];
                    squares = fmaf(y, y, squares);
                    peak = fmaxf(peak, fabsf(y));
                }
            }
            float maximum = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 1));
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 2));
            const __nv_fp8_e4m3 sf(maximum ? fmaxf(maximum / 6.f, 0x1p-9f) : 0.f);
            const float scale = float(sf);
            const float inverse = maximum ? 1.f / scale : 0.f;
            const unsigned word = emboquant::fp4_pair(v.x * inverse, v.y * inverse) |
                                  (emboquant::fp4_pair(v.z * inverse, v.w * inverse) << 8);
            static_cast<uint16_t*>(a.fp4)[size_t(row) * (kpad / 4) + col / 4] = word;
            if (!(threadIdx.x & 3))
                static_cast<uint8_t*>(a.sfa)[emboquant::sfa_offset(row, col / 16, kpad)] = sf.__x;
            float group_sum = flash_rt::fp4::twice_sum4(word) * (.5f * scale);
            #pragma unroll
            for (int d = 16; d; d >>= 1)
                group_sum += __shfl_down_sync(0xffffffffu, group_sum, d);
            if (!(threadIdx.x & 31)) {
                if (packed_sums)
                    store_fp4_sum<true>(a.fp4_group_sums, row, col / 128, 16, group_sum);
                else
                    store_fp4_sum<false>(a.fp4_group_sums, row, col / 128, kpad / 128, group_sum);
            }
        }
    }
    if (packed_sums && threadIdx.x < 7)
        store_fp4_sum<true>(a.fp4_group_sums, row, 9 + threadIdx.x, 16, 0.f);
    squares = block_reduce<false>(squares, warp_values);
    peak = block_reduce<true>(peak, warp_values);
    const int count = gridDim.y * a.m;
    auto* summaries = static_cast<float2*>(a.workspace);
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> arrived(*reinterpret_cast<unsigned*>(summaries + count));
    if (threadIdx.x == 0) {
        summaries[blockIdx.y * a.m + row] = make_float2(squares, peak);
        is_last = arrived.fetch_add(1, cuda::memory_order_acq_rel) == unsigned(count - 1);
    }
    __syncthreads();
    if (!is_last) return;
    float total = 0.f, largest = 0.f;
    for (int i = threadIdx.x; i < count; i += threads) {
        float2 partial = summaries[i];
        total += partial.x;
        largest = fmaxf(largest, partial.y);
    }
    total = block_reduce<false>(total, warp_values);
    largest = block_reduce<true>(largest, warp_values);
    if (!threadIdx.x) {
        const float rms = sqrtf(total / (float(a.m) * a.k));
        *a.route = emboquant::select_precision(rms, largest, a.thresholds, a.forced_bits, a.min_bits, a.crest_weight);
        arrived.store(0, cuda::memory_order_release);
    }
}
// A lane consumes eight contiguous gate values and their adjacent up-projection
// values. Two lanes share a scale byte and sixteen lanes share a QG128 sum.
__device__ __forceinline__ float2 gated_block_summary(float squares, float peak, float2 *scratch) {
    constexpr unsigned mask = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int delta = 16; delta; delta /= 2)
        squares += __shfl_down_sync(mask, squares, delta);
    // Absolute values have the same ordering as their unsigned bit patterns.
    peak = __uint_as_float(__reduce_max_sync(mask, __float_as_uint(peak)));
    if (!lane) scratch[threadIdx.x / 32] = make_float2(squares, peak);
    __syncthreads();
    float2 result{};
    if (threadIdx.x < 32) {
        const float2 pair = lane < warps ? scratch[lane] : make_float2(0.f, 0.f);
        squares = pair.x;
        #pragma unroll
        for (int delta = warps / 2; delta; delta /= 2)
            squares += __shfl_down_sync(mask, squares, delta);
        result = make_float2(squares, __uint_as_float(__reduce_max_sync(mask, __float_as_uint(pair.y))));
    }
    return result;
}

template<bool SwiGLU>
__device__ __forceinline__ float gated_value(float x, float up) {
    if constexpr (SwiGLU)
        return (x / (1.f + expf(-x))) * up;
    const float z = 0.7978845608028654f * x * fmaf(0.044715f, x * x, 1.f);
    return ((.5f * x) * (1.f + tanhf(z))) * up;
}

template<bool SwiGLU, int HB = 0>
__global__ void gated_model_fp4(MsProducer a) {
    __shared__ float2 warp_values[warps];
    __shared__ int is_last;
    const int tid = threadIdx.x, row = blockIdx.y, stripe = blockIdx.x;
    const int word = stripe * threads + tid;
    const int groups = a.k / 128;
    float squares = 0.f, peak = 0.f;
    if (word < a.k / 8) {
        const auto *gate = static_cast<const bf16*>(a.x) + size_t(row) * a.x_stride;
        const auto *up = static_cast<const bf16*>(a.aux) + size_t(row) * a.aux_stride;
        const uint4 left = reinterpret_cast<const uint4*>(gate)[word];
        const uint4 right = reinterpret_cast<const uint4*>(up)[word];
        float vals[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 x = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&left)[j]);
            const float2 r = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&right)[j]);
            vals[2 * j] = gated_value<SwiGLU>(x.x, r.x);
            vals[2 * j + 1] = gated_value<SwiGLU>(x.y, r.y);
        }
        // Both served K dimensions contain only full QG128 groups, including
        // the last warp's 16-lane subgroup at the partial CTA boundary.
        const unsigned mask = __activemask();
        if constexpr (HB != 0)
            apply_oct_static<HB>(vals, tid & 31, a.hadamard_block, mask);
        float2 values[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float y0 = vals[2 * j], y1 = vals[2 * j + 1];
            values[j] = make_float2(y0, y1);
            squares = fmaf(y1, y1, fmaf(y0, y0, squares));
            peak = fmaxf(peak, fmaxf(fabsf(y0), fabsf(y1)));
        }
        peak = fmaxf(peak, __shfl_xor_sync(mask, peak, 1));
        const __nv_fp8_e4m3 sf(peak ? fmaxf(peak / 6.f, 0x1p-9f) : 0.f);
        const float scale = float(sf), inverse = peak ? __frcp_rn(scale) : 0.f;
        unsigned packed = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            packed |= emboquant::fp4_pair(values[j].x * inverse, values[j].y * inverse) << (j * 8);
        static_cast<uint32_t*>(a.fp4)[size_t(row) * (a.k / 8) + word] = packed;
        if (!(tid & 1))
            static_cast<uint8_t*>(a.sfa)[emboquant::sfa_offset(row, word / 2, a.k)] = sf.__x;
        float sum = (flash_rt::fp4::twice_sum4(packed) + flash_rt::fp4::twice_sum4(packed >> 16))
                    * (.5f * scale);
        #pragma unroll
        for (int delta = 8; delta; delta /= 2)
            sum += __shfl_down_sync(mask, sum, delta, 16);
        if (!(tid & 15)) a.fp4_group_sums[size_t(row) * groups + word / 16] = sum;
    }

    const float2 stats = gated_block_summary(squares, peak, warp_values);
    const int count = gridDim.x * a.m;
    auto *summaries = static_cast<float2*>(a.workspace);
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> arrived(*reinterpret_cast<unsigned*>(summaries + count));
    if (!tid) {
        summaries[stripe * a.m + row] = stats;
        is_last = arrived.fetch_add(1, cuda::memory_order_acq_rel) == unsigned(count - 1);
    }
    __syncthreads();
    if (!is_last) return;
    float total = 0.f, largest = 0.f;
    for (int i = tid; i < count; i += threads) {
        const float2 partial = summaries[i];
        total += partial.x;
        largest = fmaxf(largest, partial.y);
    }
    const float2 all = gated_block_summary(total, largest, warp_values);
    if (!tid) {
        const float rms = sqrtf(all.x / (float(a.m) * a.k));
        *a.route = emboquant::select_precision(rms, all.y, a.thresholds, a.forced_bits, a.min_bits, a.crest_weight);
        arrived.store(0, cuda::memory_order_release);
    }
}
#include "model_row_producer.cuh"
}  // namespace

extern "C" uint64_t ms_producer_workspace(int m) {
    return m > 0 ? uint64_t(m) * sizeof(float2) + sizeof(unsigned) : 0;
}

template<bool Siglip>
static int validate_producer(const MsProducer* a) {
    const int min_x_stride = (a && (a->mode == 10 || a->mode == 11)) ? 2 * a->k : (a ? a->k : 0);
    if (!a || a->m <= 0 || a->k <= 0 || a->k > INT_MAX - 512 ||
        (a->x_stride && a->x_stride < min_x_stride) ||
        ((a->mode == 10 || a->mode == 11) && a->x_stride < 2 * a->k) ||
        (a->aux_stride && a->aux_stride < a->k) ||
        (a->min_bits != 0 && a->min_bits != 2 && a->min_bits != 4 && a->min_bits != 6 && a->min_bits != 8) ||
        (a->hadamard_block != 0 && a->hadamard_block != 16 && a->hadamard_block != 32 && a->hadamard_block != 128) ||
        (a->hadamard_block != 0 && a->k % a->hadamard_block != 0) ||
        !a->x || !a->thresholds || !a->route || !a->workspace ||
        a->fp8_layout < 0 || a->fp8_layout > 5 ||
        ((a->fp8_layout == 1 || a->fp8_layout == 2 || a->fp8_layout == 4) && (!a->fp8 || !a->fp8_group_sums || a->m > INT_MAX - 15)) || ((a->fp8_layout == 3 || a->fp8_layout == 5) && !a->fp8) ||
        (a->fp4_group_sums && !a->fp4) || (a->fp8_group_sums && !a->fp8) || bool(a->fp8) != bool(a->row_scale) || bool(a->fp4) != bool(a->sfa) ||
        (!a->fp8 && !a->fp4) || a->mode < 0 || a->mode > 11 ||
        ((a->mode == 4 || a->mode == 5 || a->mode == 7) && !a->aux) ||
        (a->mode == 3 && (!a->mod_scale || !a->shift || (a->mod_rows != 1 && a->mod_rows != a->m))) ||
        (a->gate_out && (!a->gate || a->mode != 3)) ||
        (a->mode >= 1 && a->mode <= 3 && !(a->eps > 0.f)))
        return cudaErrorInvalidValue;
    using emboquant::aligned;
    if constexpr (Siglip) {
        if ((a->m != 256 && a->m != 512) || a->k != 1152 || !a->fp4_group_sums || !aligned(a->fp4_group_sums, 16))
            return cudaErrorInvalidValue;
    }
    if (!aligned(a->workspace, 8) || !aligned(a->fp8, a->fp8_layout ? 16 : 4) ||
        !aligned(a->fp4, 2) || !aligned(a->fp4_group_sums, 4) || !aligned(a->route, 4) || !aligned(a->forced_bits, 4) ||
        !aligned(a->row_scale, 4) || !aligned(a->fp8_group_sums, 4) || !aligned(a->thresholds, 4))
        return cudaErrorInvalidValue;
    return cudaSuccess;
}

template<bool Siglip>
static int launch_producer(const MsProducer* a, void* stream) {
    const int status = validate_producer<Siglip>(a);
    if (status != cudaSuccess) return status;
    auto s = static_cast<cudaStream_t>(stream);
    int rows = (a->fp8_layout == 1 || a->fp8_layout == 2 || a->fp8_layout == 4) ? (a->m + 15) / 16 * 16 : a->m;
    if constexpr (Siglip) {
        produce<true, true><<<rows, threads, a->k * sizeof(float), s>>>(*a);
    } else if (a->k <= cache_columns) {
        produce<true><<<rows, threads, a->k * sizeof(float), s>>>(*a);
    } else {
        produce<false><<<rows, threads, 0, s>>>(*a);
    }
    return cudaGetLastError();
}

extern "C" int ms_produce(const MsProducer* a, void* stream) {
    return launch_producer<false>(a, stream);
}

extern "C" int ms_produce_siglip(const MsProducer* a, void* stream) {
    return launch_producer<true>(a, stream);
}

extern "C" int ms_produce_model_fp4(const MsProducer* a, int packed_sums, void* stream) {
    if (!a || !a->fp4 || !a->sfa || !a->fp4_group_sums || !a->workspace || !a->x ||
        !a->thresholds || !a->route || a->row_scale || a->fp8 || a->value_out || a->gate_out ||
        a->mode == 3 || a->mode < 0 || a->mode > 9 || a->k % 4 || a->k <= 0 ||
        a->k > 16384 || a->m <= 0 || (a->x_stride % 4) || a->x_stride < a->k ||
        ((a->mode == 1 || a->mode == 2) && !(a->eps > 0.f)) ||
        (a->min_bits != 0 && a->min_bits != 2 && a->min_bits != 4 && a->min_bits != 6 && a->min_bits != 8) ||
        (a->hadamard_block != 0 && a->hadamard_block != 16 && a->hadamard_block != 32 && a->hadamard_block != 128) ||
        (a->hadamard_block != 0 && a->k % a->hadamard_block != 0) ||
        !emboquant::aligned(a->x, 8) ||
        ((a->mode == 4 || a->mode == 5 || a->mode == 7) && (!a->aux || a->aux_stride < a->k)) ||
        (packed_sums && (a->k != 1152 || (a->m != 256 && a->m != 512))))
        return cudaErrorInvalidValue;
    auto s = static_cast<cudaStream_t>(stream);
    const bool full_gate = (a->mode == 5 && a->k == 11008) || (a->mode == 7 && a->k == 16384);
    if (full_gate && a->m <= 65535 && a->x_stride % 8 == 0 && a->aux_stride % 8 == 0 &&
        emboquant::aligned(a->x, 16) && emboquant::aligned(a->aux, 16) && emboquant::aligned(a->fp4, 4)) {
        const dim3 grid((a->k + 2047) / 2048, a->m);
        if (a->mode == 5) {
            if (!a->hadamard_block) gated_model_fp4<true, 0><<<grid, threads, 0, s>>>(*a);
            else if (a->hadamard_block == 16) gated_model_fp4<true, 16><<<grid, threads, 0, s>>>(*a);
            else gated_model_fp4<true, -1><<<grid, threads, 0, s>>>(*a);
        } else {
            if (!a->hadamard_block) gated_model_fp4<false, 0><<<grid, threads, 0, s>>>(*a);
            else if (a->hadamard_block == 16) gated_model_fp4<false, 16><<<grid, threads, 0, s>>>(*a);
            else gated_model_fp4<false, -1><<<grid, threads, 0, s>>>(*a);
        }
        return cudaGetLastError();
    }
    auto launch_mfp4 = [&](auto tag_iter, auto tag_norm, dim3 grid_dim) {
        constexpr int It = decltype(tag_iter)::value;
        constexpr bool Nm = decltype(tag_norm)::value;
        if (!a->hadamard_block) model_fp4<It, Nm, 0><<<grid_dim, threads, 0, s>>>(*a, packed_sums);
        else if (a->hadamard_block == 16) model_fp4<It, Nm, 16><<<grid_dim, threads, 0, s>>>(*a, packed_sums);
        else model_fp4<It, Nm, -1><<<grid_dim, threads, 0, s>>>(*a, packed_sums);
    };
    if (a->mode == 1 || a->mode == 2) {
        if (a->k > 4096) return cudaErrorInvalidValue;
        if (a->k <= 1024) launch_mfp4(std::integral_constant<int, 1>{}, std::true_type{}, dim3(a->m));
        else if (a->k <= 2048) launch_mfp4(std::integral_constant<int, 2>{}, std::true_type{}, dim3(a->m));
        else launch_mfp4(std::integral_constant<int, 4>{}, std::true_type{}, dim3(a->m));
    } else {
        const dim3 grid(a->m, (a->k + 2047) / 2048);
        launch_mfp4(std::integral_constant<int, 2>{}, std::false_type{}, grid);
    }
    return cudaGetLastError();
}

enum ModelRowFlags {
    kPackedFp4Sums = 1,
    kSkipForcedScore = 2,
};

template<int Threads, int Iterations, bool Fp4, int Rows = 1, int Mode = -1, int Width = 4>
static int launch_model_rows(const MsProducer& a, int flags, cudaStream_t stream) {
    const int row_limit = Fp4 || (a.m == 50 && a.fp8_layout == 4) ? 60 :
                          a.fp8_layout == 5 && (a.m == 177 || a.m == 2048) ? 40 : 20;
    const int row_tiles = Threads == 32 ? (a.m + Rows - 1) / Rows : a.m;
    const int blocks = std::min(row_tiles, row_limit);
    const dim3 block(Threads, Rows);
    const bool packed = flags & kPackedFp4Sums;
    if (!a.hadamard_block)
        model_row_producer<Threads, Iterations, Fp4, Rows, Mode, 0, Width><<<blocks, block, 0, stream>>>(a, packed);
    else if (a.hadamard_block == 16)
        model_row_producer<Threads, Iterations, Fp4, Rows, Mode, 16, Width><<<blocks, block, 0, stream>>>(a, packed);
    else
        model_row_producer<Threads, Iterations, Fp4, Rows, Mode, -1, Width><<<blocks, block, 0, stream>>>(a, packed);
    return cudaGetLastError();
}

template<int K, int Threads, int Mode, int M = 10>
static int launch_model_quad_rows(const MsProducer& a, int flags, cudaStream_t stream) {
    const bool score = !(flags & kSkipForcedScore);
    if (!a.hadamard_block)
        model_quad_row_producer<K, Threads, Mode, M, 0><<<M, Threads, 0, stream>>>(a, score);
    else if (a.hadamard_block == 16)
        model_quad_row_producer<K, Threads, Mode, M, 16><<<M, Threads, 0, stream>>>(a, score);
    else
        model_quad_row_producer<K, Threads, Mode, M, -1><<<M, Threads, 0, stream>>>(a, score);
    return cudaGetLastError();
}

template<bool Fp4>
static int dispatch_model_rows(const MsProducer& a, int flags, cudaStream_t s) {
    // Independent row groups issue the second and third short rows together.
    // The full CTA participates in every barrier, including a partial row tile.
    if constexpr (!Fp4) {
        if (a.m == 50 && a.fp8_layout == 4) {
            if (a.k == 720) {
                if (!a.mode) return launch_model_quad_rows<720, 192, 0, 50>(a, flags, s);
                if (a.mode == 1) return launch_model_quad_rows<720, 192, 1, 50>(a, flags, s);
                if (a.mode == 9) return launch_model_quad_rows<720, 192, 9, 50>(a, flags, s);
            }
            if (a.k == 960 && !a.mode) return launch_model_quad_rows<960, 256, 0, 50>(a, flags, s);
            if (a.k == 1440 && !a.mode) return launch_model_quad_rows<1440, 192, 0, 50>(a, flags, s);
            if (a.k == 2048 && a.mode == 5) return launch_model_quad_rows<2048, 256, 5, 50>(a, flags, s);
        }
        if (a.m == 177 && a.k == 320 && a.fp8_layout == 5 && !a.mode)
            return launch_model_rows<32, 3, false, 4, 0>(a, flags, s);
        if (a.m == 2048 && a.fp8_layout == 5) {
            if (a.k == 768 && a.mode == 2) return launch_model_rows<192, 1, false, 3, 2>(a, flags, s);
            if (a.k == 768 && !a.mode) return launch_model_rows<192, 1, false, 3, 0>(a, flags, s);
            if (a.k == 3072 && a.mode == 8) return launch_model_rows<256, 3, false, 2, 8>(a, flags, s);
            if (a.k == 3072 && !a.mode) return launch_model_rows<256, 3, false, 2, 0>(a, flags, s);
        }
        if (a.m == 10 && a.fp8_layout == 4) {
            if (a.k == 1024 && a.mode == 1) return launch_model_quad_rows<1024, 256, 1>(a, flags, s);
            if (a.k == 1024 && !a.mode) return launch_model_quad_rows<1024, 256, 0>(a, flags, s);
            if (a.k == 2048 && !a.mode) return launch_model_quad_rows<2048, 512, 0>(a, flags, s);
            if (a.k == 4096 && a.mode == 7) return launch_model_quad_rows<4096, 512, 7>(a, flags, s);
        }
        if (a.m == 10 && a.k == 1024) {
            if (a.mode == 1) return launch_model_rows<256, 1, false, 1, 1>(a, flags, s);
            if (!a.mode) return launch_model_rows<256, 1, false, 1, 0>(a, flags, s);
        }
        if (a.m == 10 && a.k == 2048 && !a.mode)
            return launch_model_rows<512, 1, false, 1, 0>(a, flags, s);
        if (a.m == 10 && a.k == 4096 && a.mode == 7)
            return launch_model_rows<512, 2, false, 1, 7>(a, flags, s);
        if (a.m == 41 && a.k == 1536) {
            if (a.mode == 3) return launch_model_rows<192, 2, false, 3, 3>(a, flags, s);
            if (a.mode == 2) return launch_model_rows<192, 2, false, 3, 2>(a, flags, s);
            if (!a.mode) return launch_model_rows<192, 2, false, 3, 0>(a, flags, s);
        }
        if (a.m == 41 && a.k == 6144 && a.mode == 8)
            return launch_model_rows<256, 6, false, 2, 8>(a, flags, s);
        if (a.m == 41 && a.k == 6144 && !a.mode)
            return launch_model_rows<256, 6, false, 2, 0>(a, flags, s);
        if (a.m == 34 && a.k == 768) {
            if (a.mode == 2) return launch_model_rows<192, 1, false, 2, 2>(a, flags, s);
            if (!a.mode) return launch_model_rows<192, 1, false, 2, 0>(a, flags, s);
        }
        if (a.m == 34 && a.k == 3072 && a.mode == 8)
            return launch_model_rows<256, 3, false, 2, 8>(a, flags, s);
        if (a.m == 34 && a.k == 3072 && !a.mode)
            return launch_model_rows<256, 3, false, 2, 0>(a, flags, s);
    } else {
        using emboquant::aligned;
        const bool wide_load = a.k % 8 == 0 && a.x_stride % 8 == 0 && a.aux_stride % 8 == 0 &&
            aligned(a.x, 16) && aligned(a.aux, 16) && aligned(a.weight, 16) && aligned(a.bias, 16) &&
            aligned(a.shift, 16) && aligned(a.mod_scale, 16) && aligned(a.gate, 16) &&
            aligned(a.value_out, 16) && aligned(a.gate_out, 16) && aligned(a.fp4, 4);
        if (wide_load && a.m >= 64 && a.m != 2048) {
            if (a.k == 1024) return launch_model_rows<128, 1, true, 2, -1, 8>(a, flags, s);
            if (a.k == 1152 && a.mode == 2) return launch_model_rows<160, 1, true, 2, 2, 8>(a, flags, s);
            if (a.k == 1152) return launch_model_rows<160, 1, true, 2, -1, 8>(a, flags, s);
            if (a.k == 2048 && a.mode == 1) return launch_model_rows<128, 2, true, 2, 1, 8>(a, flags, s);
            if (a.k == 2048) return launch_model_rows<128, 2, true, 2, -1, 8>(a, flags, s);
            if (a.k == 4096 && a.mode == 1) return launch_model_rows<256, 2, true, 2, 1, 8>(a, flags, s);
            if (a.k == 4096) return launch_model_rows<256, 2, true, 1, -1, 8>(a, flags, s);
            if (a.k == 4304) return launch_model_rows<288, 2, true, 1, -1, 8>(a, flags, s);
        }
        if (wide_load && a.k == 6144 && (a.m == 41 || a.m == 149))
            return launch_model_rows<256, 3, true, 1, -1, 8>(a, flags, s);
        if (a.m == 2048) {
            if (a.k == 768 && a.mode == 2) return launch_model_rows<192, 1, true, 4, 2>(a, flags, s);
            if (a.k == 768 && !a.mode) return launch_model_rows<192, 1, true, 4, 0>(a, flags, s);
            if (a.k == 3072 && a.mode == 8) return launch_model_rows<256, 3, true, 3, 8>(a, flags, s);
            if (a.k == 3072 && !a.mode) return launch_model_rows<256, 3, true, 3, 0>(a, flags, s);
        }
        if (a.m >= 64 && a.mode == 2 && a.k == 1152)
            return launch_model_rows<288, 1, true, 2, 2>(a, flags, s);
        if (a.m >= 64 && a.mode == 1 && a.k == 2048)
            return launch_model_rows<256, 2, true, 2, 1>(a, flags, s);
        if (a.m >= 64 && a.mode == 1 && a.k == 4096)
            return launch_model_rows<256, 4, true, 2, 1>(a, flags, s);
    }
    switch (a.k) {
    case 256: return launch_model_rows<64, 1, Fp4>(a, flags, s);
    case 320: return launch_model_rows<96, 1, Fp4>(a, flags, s);
    case 720:
    case 768: return launch_model_rows<192, 1, Fp4>(a, flags, s);
    case 960:
    case 1024: return launch_model_rows<256, 1, Fp4>(a, flags, s);
    case 1152: return launch_model_rows<288, 1, Fp4>(a, flags, s);
    case 1440:
    case 1536: return launch_model_rows<384, 1, Fp4>(a, flags, s);
    case 2048: return launch_model_rows<256, 2, Fp4>(a, flags, s);
    case 2176:
    case 2560:
    case 3072: return launch_model_rows<384, 2, Fp4>(a, flags, s);
    case 4096: return launch_model_rows<512, 2, Fp4>(a, flags, s);
    case 4304: return launch_model_rows<288, 4, Fp4>(a, flags, s);
    case 6144: return launch_model_rows<384, 4, Fp4>(a, flags, s);
    case 8192: return launch_model_rows<512, 4, Fp4>(a, flags, s);
    case 11008: return launch_model_rows<512, 6, Fp4>(a, flags, s);
    case 16384: return launch_model_rows<512, 8, Fp4>(a, flags, s);
    default: return cudaErrorInvalidValue;
    }
}

static int produce_model_rows(const MsProducer* a, int flags, void* stream) {
    const bool packed_sums = flags & kPackedFp4Sums;
    const int status = packed_sums ? validate_producer<true>(a) : validate_producer<false>(a);
    if (status != cudaSuccess) return status;
    using emboquant::aligned;
    if (a->x_stride < a->k || a->x_stride % 4 ||
        (a->aux && (a->aux_stride < a->k || a->aux_stride % 4)) ||
        !aligned(a->x, 8) || !aligned(a->aux, 8) || !aligned(a->weight, 8) || !aligned(a->bias, 8) ||
        !aligned(a->mod_scale, 8) || !aligned(a->shift, 8) || !aligned(a->gate, 8) ||
        !aligned(a->gate_out, 8) || !aligned(a->value_out, 8)) return cudaErrorInvalidValue;
    auto s = static_cast<cudaStream_t>(stream);
    if (a->fp4 && a->fp4_group_sums && !a->fp8) return dispatch_model_rows<true>(*a, flags, s);
    if (!packed_sums && !a->fp4 && a->fp8 &&
        ((a->m <= 64 && (a->fp8_layout == 1 || a->fp8_layout == 4)) || a->fp8_layout == 5))
        return dispatch_model_rows<false>(*a, flags, s);
    return cudaErrorInvalidValue;
}

extern "C" int ms_produce_model_rows(const MsProducer* a, int packed_sums, void* stream) {
    return produce_model_rows(a, packed_sums ? kPackedFp4Sums : 0, stream);
}

extern "C" int ms_produce_model_rows_inference(const MsProducer* a, int packed_sums, void* stream) {
    return produce_model_rows(a, (packed_sums ? kPackedFp4Sums : 0) | kSkipForcedScore, stream);
}
