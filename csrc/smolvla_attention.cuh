// Included by attention_bridge.cu. All buffers use the SmolVLA 15:5 GQA layout.
#pragma once

#include <math_constants.h>

namespace smolvla_attention {
using bf16 = __nv_bfloat16;
using word = uint32_t;

constexpr int prefix_rows = 177;
constexpr int suffix_rows = 50;
constexpr int kv_heads = 5;
constexpr int q_heads = 15;
constexpr int dim = 64;

enum Mode { Prefix, Self, Cross };

struct Arguments {
    const bf16 *q, *k, *v;
    const float *cos, *sin;
    const uint8_t *valid;
    bf16 *kc, *vc, *out;
    int q_stride, k_stride, v_stride;
};

struct Pair {
    word low, high;
};

union Vector {
    uint4 packed;
    word pairs[4];
};

__device__ __forceinline__ word pack(float x, float y) {
    word pair;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pair) : "f"(y), "f"(x));
    return pair;
}

__device__ __forceinline__ float unpack(word x, int half) {
    return float(__ushort_as_bfloat16(static_cast<unsigned short>(x >> (16 * half))));
}

__device__ __forceinline__ Pair rotate(word low, word high, const float *cos, const float *sin) {
    float a = unpack(low, 0), b = unpack(low, 1);
    float c = unpack(high, 0), d = unpack(high, 1);
    float co0 = cos[0], co1 = cos[1], si0 = sin[0], si1 = sin[1];
    return {
        pack(__fsub_rn(__fmul_rn(a, co0), __fmul_rn(c, si0)),
             __fsub_rn(__fmul_rn(b, co1), __fmul_rn(d, si1))),
        pack(__fadd_rn(__fmul_rn(c, co0), __fmul_rn(a, si0)),
             __fadd_rn(__fmul_rn(d, co1), __fmul_rn(b, si1))),
    };
}

// Each aligned 16-byte vector is intact. XOR-swizzling rows keeps the eight
// row addresses supplied to ldmatrix in eight different shared-memory banks.
__device__ __forceinline__ uint4 *vector_at(uint4 *base, int row, int vector) {
    return base + row * (dim / 8) + (vector ^ (row & 7));
}

template <bool Transpose>
__device__ __forceinline__ Pair load_b(uint4 *address) {
    word shared_address = static_cast<word>(__cvta_generic_to_shared(address));
    Pair b;
    if constexpr (Transpose)
        asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];"
                     : "=r"(b.low), "=r"(b.high) : "r"(shared_address));
    else
        asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];"
                     : "=r"(b.low), "=r"(b.high) : "r"(shared_address));
    return b;
}

__device__ __forceinline__ void mma(float (&d)[4], const word (&a)[4], Pair b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.low), "r"(b.high));
}

// Fallback prefix attention retains ATen SDPA. Each warp rotates one Q/K head
// using the preselected FP32 table and commits cache V alongside K.
template <bool Expand>
__global__ void prefix_rope(Arguments p, bf16 *expanded_k, bf16 *expanded_v) {
    constexpr int heads = q_heads + kv_heads;
    int item = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int row = item / heads, head = item % heads, lane = threadIdx.x % 32;
    if (row >= prefix_rows)
        return;
    bool query = head < q_heads;
    int h = query ? head : head - q_heads;
    int channel = h * dim + lane;
    const bf16 *src = (query ? p.q + row * p.q_stride : p.k + row * p.k_stride) + channel;
    int at = row * (query ? q_heads : kv_heads) * dim + channel;
    bf16 *dst = (query ? p.out : p.kc) + at;
    int angle = row * (dim / 2) + lane;
    float a = float(src[0]), b = float(src[dim / 2]);
    float c = p.cos[angle], s = p.sin[angle];
    bf16 lo = __float2bfloat16_rn(__fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s)));
    bf16 hi = __float2bfloat16_rn(__fadd_rn(__fmul_rn(b, c), __fmul_rn(a, s)));
    dst[0] = lo;
    dst[dim / 2] = hi;
    if (!query) {
        const bf16 *values = p.v + row * p.v_stride + channel;
        bf16 vlo = values[0], vhi = values[dim / 2];
        p.vc[at] = vlo;
        p.vc[at + dim / 2] = vhi;
        if constexpr (Expand) {
            // Same head-major layout as PyTorch repeat_interleave for SDPA.
            constexpr int group = q_heads / kv_heads;
            #pragma unroll
            for (int j = 0; j < group; ++j) {
                int idx = ((group * h + j) * prefix_rows + row) * dim + lane;
                expanded_k[idx] = lo;
                expanded_k[idx + dim / 2] = hi;
                expanded_v[idx] = vlo;
                expanded_v[idx + dim / 2] = vhi;
            }
        }
    }
}

template <Mode Kind>
__device__ __forceinline__ bool keep_key(int row, int query, const word *valid) {
    if constexpr (Kind == Self) {
        if (row >= prefix_rows)
            return row - prefix_rows <= query;
    } else {
        if (row >= prefix_rows)
            return false;
        if constexpr (Kind == Prefix)
            if (row == prefix_rows - 1 && query != row)
                return false;
    }
    return (valid[row / 32] >> (row % 32)) & 1;
}

template <int Width>
__device__ __forceinline__ bool live_prefix_tile(int row, const word *valid) {
    return (valid[row / 32] >> (row % 32)) & ((1u << Width) - 1);
}

template <Mode Kind, int Width>
__device__ __forceinline__ bool live_key_tile(int row, const word *valid) {
    if constexpr (Kind == Self) {
        if (row + Width > prefix_rows)
            return row < prefix_rows + suffix_rows;
    }
    return live_prefix_tile<Width>(row, valid);
}

template <Mode Kind, int KeyPartitions>
constexpr int key_rows_per_partition =
    ((prefix_rows + (Kind == Self ? suffix_rows : 0) + 16 * KeyPartitions - 1) / (16 * KeyPartitions)) * 16;

template <Mode Kind, int QueryTiles, int KeyPartitions>
constexpr int dynamic_shared_bytes() {
    constexpr int kv_bytes = key_rows_per_partition<Kind, KeyPartitions> * KeyPartitions * dim * sizeof(bf16);
    constexpr int partial_bytes = (KeyPartitions - 1) * QueryTiles * 3 * 16 * dim * sizeof(float);
    return kv_bytes + (kv_bytes > partial_bytes ? kv_bytes : partial_bytes);
}

template <Mode Kind, int QueryTiles, int KeyPartitions = 1>
__global__ void forward(Arguments p) {
    constexpr int q_rows = Kind == Prefix ? prefix_rows : suffix_rows;
    constexpr int k_rows = Kind == Self ? prefix_rows + suffix_rows : prefix_rows;
    constexpr int keys_per_partition = key_rows_per_partition<Kind, KeyPartitions>;
    constexpr int padded_keys = KeyPartitions * keys_per_partition;
    constexpr int warps_per_partition = QueryTiles * 3;
    constexpr int warps = warps_per_partition * KeyPartitions;
    constexpr int threads = 32 * warps;
    constexpr int valid_words = (prefix_rows + 31) / 32;
    __shared__ uint4 local_kv[KeyPartitions == 1 ? padded_keys * (dim / 8) : 1];
    extern __shared__ __align__(16) unsigned char storage[];
    auto shared_v = reinterpret_cast<uint4 *>(storage);
    auto kv = KeyPartitions == 1 ? local_kv : shared_v + padded_keys * (dim / 8);
    __shared__ float row_max[KeyPartitions == 1 ? 1 : KeyPartitions * warps_per_partition][16];
    __shared__ float row_sum[KeyPartitions == 1 ? 1 : KeyPartitions * warps_per_partition][16];
    __shared__ word valid[valid_words];
    __shared__ int position[Kind == Prefix ? prefix_rows : 1];
    __shared__ int prefix_length;

    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int warp_in_partition = KeyPartitions == 1 ? warp : warp % warps_per_partition;
    int partition = KeyPartitions == 1 ? 0 : warp / warps_per_partition;
    int key_begin = partition * keys_per_partition;
    int head = blockIdx.x, tile = blockIdx.y;
    int q_head = head * 3 + warp_in_partition % 3;
    int q_tile = QueryTiles * tile + warp_in_partition / 3;
    if (warp == 0) {
        int seen = 0;
        const word through_lane = 0xffffffffu >> (31 - lane);
        #pragma unroll
        for (int i = 0; i < valid_words; ++i) {
            int row = i * 32 + lane;
            word live = __ballot_sync(0xffffffff, row < prefix_rows && p.valid[row]);
            if (lane == i)
                valid[i] = live;
            if constexpr (Kind == Prefix) {
                if (row < prefix_rows) {
                    int count = seen + __popc(live & through_lane);
                    // Negative indexing in the PyTorch fallback selects the final table row.
                    position[row] = count == 0 ? prefix_rows + suffix_rows - 1 : count - 1;
                }
            }
            seen += __popc(live);
        }
        if (lane == 0)
            prefix_length = seen;
    }
    __syncthreads();

    // CTAs consume private K tiles, so attention and the cache write can share
    // a launch without assuming execution order across blocks. Tile zero owns
    // the global cache update for this KV head.
    for (int i = threadIdx.x; i < padded_keys * 4; i += threads) {
        int row = i / 4, vector = i % 4;
        Vector low{}, high{};
        int cached = (row * kv_heads + head) * (dim / 8) + vector;
        bool project = Kind == Prefix || (Kind == Self && row >= prefix_rows);
        bool read = row < k_rows;
        if constexpr (Kind == Prefix)
            read = read && (tile == 0 || keep_key<Prefix>(row, prefix_rows - 1, valid));
        else if constexpr (KeyPartitions > 1)
            read = read && (project || keep_key<Kind>(row, suffix_rows - 1, valid));
        if (read) {
            Vector value_low, value_high;
            if (project) {
                int input = Kind == Prefix ? row : row - prefix_rows;
                int pos = Kind == Prefix ? position[row] : prefix_length + input;
                auto key = reinterpret_cast<const uint4 *>(p.k + input * p.k_stride + head * dim);
                low.packed = key[vector];
                high.packed = key[vector + 4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int angle = pos * (dim / 2) + vector * 8 + j * 2;
                    Pair pair = rotate(low.pairs[j], high.pairs[j], p.cos + angle, p.sin + angle);
                    low.pairs[j] = pair.low;
                    high.pairs[j] = pair.high;
                }
                if (tile == 0 || KeyPartitions > 1) {
                    auto values = reinterpret_cast<const uint4 *>(p.v + input * p.v_stride + head * dim);
                    value_low.packed = values[vector];
                    value_high.packed = values[vector + 4];
                }
                if (tile == 0) {
                    auto out_k = reinterpret_cast<uint4 *>(p.kc);
                    auto out_v = reinterpret_cast<uint4 *>(p.vc);
                    out_k[cached] = low.packed;
                    out_k[cached + 4] = high.packed;
                    out_v[cached] = value_low.packed;
                    out_v[cached + 4] = value_high.packed;
                }
            } else {
                auto keys = reinterpret_cast<const uint4 *>(p.kc);
                low.packed = keys[cached];
                high.packed = keys[cached + 4];
                if constexpr (KeyPartitions > 1) {
                    auto values = reinterpret_cast<const uint4 *>(p.vc);
                    value_low.packed = values[cached];
                    value_high.packed = values[cached + 4];
                }
            }
            if constexpr (KeyPartitions > 1) {
                *vector_at(shared_v, row, vector) = value_low.packed;
                *vector_at(shared_v, row, vector + 4) = value_high.packed;
            }
        } else if constexpr (KeyPartitions > 1) {
            *vector_at(shared_v, row, vector) = uint4{};
            *vector_at(shared_v, row, vector + 4) = uint4{};
        }
        *vector_at(kv, row, vector) = low.packed;
        *vector_at(kv, row, vector + 4) = high.packed;
    }

    int q0 = q_tile * 16 + lane / 4, q1 = q0 + 8;
    bool q0_live = q0 < q_rows, q1_live = q1 < q_rows;
    if constexpr (Kind == Prefix) {
        q0_live = q0_live && ((valid[q0 / 32] >> (q0 % 32)) & 1);
        q1_live = q1_live && ((valid[q1 / 32] >> (q1 % 32)) & 1);
    }
    word q[4][4]{};
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        bool live = j == 0 ? q0_live : q1_live;
        int row = j == 0 ? q0 : q1;
        if (live) {
            int pos = Kind == Prefix ? position[row] : (Kind == Self ? prefix_length + row : row);
            const auto src = reinterpret_cast<const word *>(p.q + row * p.q_stride + q_head * dim);
            #pragma unroll
            for (int block = 0; block < 2; ++block) {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    int col = block * 8 + half * 4 + lane % 4;
                    int angle = pos * (dim / 2) + col * 2;
                    Pair pair = rotate(src[col], src[col + 16], p.cos + angle, p.sin + angle);
                    q[block][j + 2 * half] = pair.low;
                    q[block + 2][j + 2 * half] = pair.high;
                }
            }
        }
    }
    __syncthreads();

    float scores[keys_per_partition / 8][4];
    float max0 = -CUDART_INF_F, max1 = -CUDART_INF_F;
    #pragma unroll
    for (int k = 0; k < keys_per_partition / 8; ++k) {
        int key = key_begin + 8 * k;
        float score[4]{};
        if (live_key_tile<Kind, 8>(key, valid)) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                auto b = load_b<false>(vector_at(kv, key + lane % 8, 2 * c + (lane / 8) % 2));
                mma(score, q[c], b);
            }
        }
        int col = key + 2 * (lane % 4);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            scores[k][i] = q0_live && keep_key<Kind>(col + i, q0, valid) ? score[i] * 0.125f : -CUDART_INF_F;
            scores[k][i + 2] = q1_live && keep_key<Kind>(col + i, q1, valid) ? score[i + 2] * 0.125f : -CUDART_INF_F;
            max0 = fmaxf(max0, scores[k][i]);
            max1 = fmaxf(max1, scores[k][i + 2]);
        }
    }
    #pragma unroll
    for (int delta = 2; delta > 0; delta >>= 1) {
        max0 = fmaxf(max0, __shfl_xor_sync(0xffffffff, max0, delta));
        max1 = fmaxf(max1, __shfl_xor_sync(0xffffffff, max1, delta));
    }
    int row_in_tile = lane / 4;
    if constexpr (KeyPartitions > 1) {
        if (lane % 4 == 0) {
            row_max[warp][row_in_tile] = max0;
            row_max[warp][row_in_tile + 8] = max1;
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < KeyPartitions; ++i) {
            const float *other = row_max[i * warps_per_partition + warp_in_partition];
            max0 = fmaxf(max0, other[row_in_tile]);
            max1 = fmaxf(max1, other[row_in_tile + 8]);
        }
    }
    max0 = isfinite(max0) ? max0 : 0.f;
    max1 = isfinite(max1) ? max1 : 0.f;

    float sum0 = 0.f, sum1 = 0.f;
    #pragma unroll
    for (int k = 0; k < keys_per_partition / 8; ++k) {
        float *s = scores[k];
        s[0] = expf(s[0] - max0);
        s[1] = expf(s[1] - max0);
        s[2] = expf(s[2] - max1);
        s[3] = expf(s[3] - max1);
        sum0 += s[0] + s[1];
        sum1 += s[2] + s[3];
    }
    #pragma unroll
    for (int delta = 2; delta > 0; delta >>= 1) {
        sum0 += __shfl_xor_sync(0xffffffff, sum0, delta);
        sum1 += __shfl_xor_sync(0xffffffff, sum1, delta);
    }
    if constexpr (KeyPartitions > 1) {
        if (lane % 4 == 0) {
            row_sum[warp][row_in_tile] = sum0;
            row_sum[warp][row_in_tile + 8] = sum1;
        }
        __syncthreads();
        sum0 = sum1 = 0.f;
        #pragma unroll
        for (int i = 0; i < KeyPartitions; ++i) {
            const float *other = row_sum[i * warps_per_partition + warp_in_partition];
            sum0 += other[row_in_tile];
            sum1 += other[row_in_tile + 8];
        }
    }
    float inv0 = sum0 > 0.f ? __frcp_rn(sum0) : 0.f;
    float inv1 = sum1 > 0.f ? __frcp_rn(sum1) : 0.f;

    if constexpr (KeyPartitions == 1) {
        // Fit the prefix CTA in one shared buffer by replacing K with V.
        __syncthreads();
        for (int i = threadIdx.x; i < padded_keys * (dim / 8); i += threads) {
            int row = i / (dim / 8), vector = i % (dim / 8);
            uint4 val{};
            bool read = row < k_rows;
            if constexpr (Kind == Prefix)
                read = read && keep_key<Prefix>(row, prefix_rows - 1, valid);
            if (read) {
                bool project = Kind == Prefix || (Kind == Self && row >= prefix_rows);
                int input = Kind == Prefix ? row : row - prefix_rows;
                const bf16 *src = project ? p.v + input * p.v_stride : p.vc + row * kv_heads * dim;
                val = reinterpret_cast<const uint4 *>(src + head * dim)[vector];
            }
            *vector_at(kv, row, vector) = val;
        }
        __syncthreads();
        shared_v = kv;
    }

    float result[8][4]{};
    #pragma unroll
    for (int k = 0; k < keys_per_partition / 16; ++k) {
        int key = key_begin + k * 16;
        if (!live_key_tile<Kind, 16>(key, valid))
            continue;
        word probs[4];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float *s = scores[2 * k + i];
            // LeRobot casts normalized softmax probabilities to BF16 before PV.
            probs[2 * i] = pack(s[0] * inv0, s[1] * inv0);
            probs[2 * i + 1] = pack(s[2] * inv1, s[3] * inv1);
        }
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            auto b = load_b<true>(vector_at(shared_v, key + lane % 16, c));
            mma(result[c], probs, b);
        }
    }
    if constexpr (KeyPartitions > 1) {
        // K is dead after the softmax reductions. Each nonzero partition
        // publishes its partial PV, then partition zero sums and stores it.
        auto partials = reinterpret_cast<float2 *>(kv);
        if (partition != 0) {
            int offset = ((partition - 1) * warps_per_partition + warp_in_partition) * 16 * (dim / 2);
            auto split = partials + offset;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                int j = (c * 16 + row_in_tile) * 4 + lane % 4;
                split[j] = make_float2(result[c][0], result[c][1]);
                split[j + 32] = make_float2(result[c][2], result[c][3]);
            }
        }
        __syncthreads();
        if (partition != 0)
            return;
        #pragma unroll
        for (int i = 0; i < KeyPartitions - 1; ++i) {
            auto split = partials + (i * warps_per_partition + warp_in_partition) * 16 * (dim / 2);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                int j = (c * 16 + row_in_tile) * 4 + lane % 4;
                float2 low = split[j], high = split[j + 32];
                result[c][0] += low.x;
                result[c][1] += low.y;
                result[c][2] += high.x;
                result[c][3] += high.y;
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        int col = 8 * c + 2 * (lane % 4);
        if (q0 < q_rows) {
            auto out = reinterpret_cast<word *>(p.out + (q0 * q_heads + q_head) * dim + col);
            *out = pack(result[c][0], result[c][1]);
        }
        if (q1 < q_rows) {
            auto out = reinterpret_cast<word *>(p.out + (q1 * q_heads + q_head) * dim + col);
            *out = pack(result[c][2], result[c][3]);
        }
    }
}
}  // namespace smolvla_attention
