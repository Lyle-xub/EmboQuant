// Included in precision_router.cu. The caller guarantees aligned BF16 vectors.
template<int Width>
struct LaneValues {
    float v[Width];
};
using LaneQuad = LaneValues<4>;

__device__ __forceinline__ LaneQuad read_quad(const void *src, size_t index) {
    const uint2 raw = reinterpret_cast<const uint2*>(static_cast<const bf16*>(src) + index)[0];
    const auto lo = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162&>(raw.x));
    const auto hi = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162&>(raw.y));
    return {{lo.x, lo.y, hi.x, hi.y}};
}

template<int Width>
__device__ __forceinline__ LaneValues<Width> read_lane(const void *src, size_t index) {
    if constexpr (Width == 4) {
        return read_quad(src, index);
    } else {
        static_assert(Width == 8);
        const uint4 raw = *reinterpret_cast<const uint4*>(static_cast<const bf16*>(src) + index);
        LaneValues<Width> values;
        #pragma unroll
        for (int j = 0; j < Width / 2; ++j) {
            const auto v = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&raw)[j]);
            values.v[2 * j] = v.x;
            values.v[2 * j + 1] = v.y;
        }
        return values;
    }
}

template<int Width>
__device__ __forceinline__ void store_lane(void *dst, size_t index, const LaneValues<Width>& v) {
    unsigned words[Width / 2];
    #pragma unroll
    for (int j = 0; j < Width / 2; ++j) {
        const auto pair = __floats2bfloat162_rn(v.v[2 * j], v.v[2 * j + 1]);
        words[j] = reinterpret_cast<const unsigned&>(pair);
    }
    if constexpr (Width == 4)
        static_cast<uint2*>(dst)[index] = make_uint2(words[0], words[1]);
    else
        static_cast<uint4*>(dst)[index] = make_uint4(words[0], words[1], words[2], words[3]);
}

template<int Mode, int Width>
__device__ __forceinline__ LaneValues<Width> transform_lane(const MsProducer& a, LaneValues<Width> x,
                                                            int row, int col, float mean, float inverse_std) {
    const int mode = Mode < 0 ? a.mode : Mode;
    if (mode >= 1 && mode <= 3) {
        const size_t mod = size_t(a.mod_rows == 1 ? 0 : row) * a.k + col;
        const auto gamma = a.weight ? read_lane<Width>(a.weight, col) : LaneValues<Width>{};
        const auto beta = a.bias ? read_lane<Width>(a.bias, col) : LaneValues<Width>{};
        const auto scale = mode == 3 ? read_lane<Width>(a.mod_scale, mod) : LaneValues<Width>{};
        const auto shift = mode == 3 ? read_lane<Width>(a.shift, mod) : LaneValues<Width>{};
        #pragma unroll
        for (int j = 0; j < Width; ++j) {
            float y = (x.v[j] - mean) * inverse_std;
            if (a.weight) y *= gamma.v[j];
            if (a.bias) y += beta.v[j];
            x.v[j] = mode == 3 ? fmaf(y, 1.f + scale.v[j], shift.v[j]) : y;
        }
    } else if (mode) {
        const bool interleaved = mode == 10 || mode == 11;
        const bool gated = mode == 4 || mode == 5 || mode == 7 || interleaved;
        const auto up = interleaved
                        ? read_lane<Width>(a.x, size_t(row) * a.x_stride + col + (col & ~63) + 64)
                        : (gated ? read_lane<Width>(a.aux, size_t(row) * a.aux_stride + col) : LaneValues<Width>{});
        #pragma unroll
        for (int j = 0; j < Width; ++j) {
            const float v = x.v[j];
            if (mode == 5 || mode == 10) x.v[j] = gated_value<true>(v, up.v[j]);
            else if (mode == 7 || mode == 8 || mode == 11) x.v[j] = gated_value<false>(v, gated ? up.v[j] : 1.f);
            else if (mode == 9) x.v[j] = silu_bf16(v);
            else {
                const float y = v * (.5f * erfcf(-v * .7071067811865475f));
                x.v[j] = gated ? y * up.v[j] : y;
            }
        }
    }
    return x;
}

// Every warp reduces the published warp leaders. Separate scratch arrays
// for dependent stages allow each block reduction to use just one barrier.
template<int Threads, bool Maximum>
__device__ __forceinline__ float reduce_row(float value, float *leaders) {
    constexpr unsigned mask = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    if constexpr (Threads == 32) {
        if constexpr (Maximum) {
            return __uint_as_float(__reduce_max_sync(mask, __float_as_uint(value)));
        } else {
            #pragma unroll
            for (int d = 16; d; d >>= 1) value += __shfl_xor_sync(mask, value, d);
            return value;
        }
    }
    if constexpr (Maximum) {
        value = __uint_as_float(__reduce_max_sync(mask, __float_as_uint(value)));
    } else {
        #pragma unroll
        for (int d = 16; d; d >>= 1) value += __shfl_down_sync(mask, value, d);
    }
    if (!lane) leaders[threadIdx.x / 32] = value;
    __syncthreads();
    value = lane < Threads / 32 ? leaders[lane] : 0.f;
    if constexpr (Maximum) {
        return __uint_as_float(__reduce_max_sync(mask, __float_as_uint(value)));
    } else {
        #pragma unroll
        for (int d = 16; d; d >>= 1) value += __shfl_xor_sync(mask, value, d);
        return value;
    }
}

__device__ __forceinline__ void store_fp4_quad(const MsProducer& a, int row, int col, int kpad,
                                               const LaneQuad& x, bool packed_sums) {
    float maximum = fmaxf(fmaxf(fabsf(x.v[0]), fabsf(x.v[1])), fmaxf(fabsf(x.v[2]), fabsf(x.v[3])));
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 1));
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 2));
    const __nv_fp8_e4m3 sf(maximum ? fmaxf(maximum / 6.f, 0x1p-9f) : 0.f);
    const float scale = float(sf);
    const float inverse = maximum ? 1.f / scale : 0.f;
    const unsigned word = emboquant::fp4_pair(x.v[0] * inverse, x.v[1] * inverse) |
                          (emboquant::fp4_pair(x.v[2] * inverse, x.v[3] * inverse) << 8);
    static_cast<uint16_t*>(a.fp4)[size_t(row) * (kpad / 4) + col / 4] = word;
    if (!(threadIdx.x & 3))
        static_cast<uint8_t*>(a.sfa)[emboquant::sfa_offset(row, col / 16, kpad)] = sf.__x;
    float sum = flash_rt::fp4::twice_sum4(word) * (.5f * scale);
    #pragma unroll
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (!(threadIdx.x & 31)) {
        if (packed_sums) store_fp4_sum<true>(a.fp4_group_sums, row, col / 128, 16, sum);
        else store_fp4_sum<false>(a.fp4_group_sums, row, col / 128, kpad / 128, sum);
    }
}

// Two lanes share a scale byte and sixteen lanes share a QG128 sum.
__device__ __forceinline__ void store_fp4_oct(const MsProducer& a, int row, int col, int kpad,
                                             const LaneValues<8>& x, bool packed_sums, unsigned mask) {
    float maximum = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) maximum = fmaxf(maximum, fabsf(x.v[j]));
    maximum = fmaxf(maximum, __shfl_xor_sync(mask, maximum, 1));
    const __nv_fp8_e4m3 sf(maximum ? fmaxf(maximum / 6.f, 0x1p-9f) : 0.f);
    const float scale = float(sf);
    const float inverse = maximum ? 1.f / scale : 0.f;
    unsigned word = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        word |= emboquant::fp4_pair(x.v[2*j] * inverse, x.v[2*j+1] * inverse) << (j * 8);
    static_cast<uint32_t*>(a.fp4)[size_t(row) * (kpad / 8) + col / 8] = word;
    if (!(threadIdx.x & 1))
        static_cast<uint8_t*>(a.sfa)[emboquant::sfa_offset(row, col / 16, kpad)] = sf.__x;
    float sum = (flash_rt::fp4::twice_sum4(word) + flash_rt::fp4::twice_sum4(word >> 16)) * (.5f * scale);
    #pragma unroll
    for (int d = 8; d; d >>= 1) sum += __shfl_down_sync(mask, sum, d, 16);
    if (!(threadIdx.x & 15)) {
        if (packed_sums) store_fp4_sum<true>(a.fp4_group_sums, row, col / 128, 16, sum);
        else store_fp4_sum<false>(a.fp4_group_sums, row, col / 128, kpad / 128, sum);
    }
}

// The first warp publishes its CTA summary. The acq_rel arrival chain lets
// the last warp safely read all earlier summaries and reset for graph replay.
__device__ __forceinline__ void publish_model_row_route(const MsProducer& a, float squares, float peak) {
    constexpr unsigned mask = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    auto *summary = static_cast<float2*>(a.workspace);
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> arrived(*reinterpret_cast<unsigned*>(summary + gridDim.x));
    int last = 0;
    if (!lane) {
        summary[blockIdx.x] = make_float2(squares, peak);
        last = arrived.fetch_add(1, cuda::memory_order_acq_rel) == gridDim.x - 1;
    }
    if (!__shfl_sync(mask, last, 0)) return;
    __syncwarp(mask);  // Publish lane 0's acquire to this warp before reading summaries.
    squares = 0.f;
    peak = 0.f;
    for (int i = lane; i < gridDim.x; i += 32) {
        const float2 partial = summary[i];
        squares += partial.x;
        peak = fmaxf(peak, partial.y);
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) squares += __shfl_down_sync(mask, squares, d);
    peak = __uint_as_float(__reduce_max_sync(mask, __float_as_uint(peak)));
    if (!lane) {
        const float rms = sqrtf(squares / (float(a.m) * a.k));
        *a.route = emboquant::select_precision(rms, peak, a.thresholds, a.forced_bits, a.min_bits, a.crest_weight);
        arrived.store(0, cuda::memory_order_release);
    }
}

template<int K, int Threads, int Mode, int M, int HB = 0>
__global__ void model_quad_row_producer(MsProducer a, bool score_forced_routes) {
    constexpr int Kpad = (K + 127) / 128 * 128;
    constexpr int Iterations = Kpad / (4 * Threads);
    constexpr unsigned mask = 0xffffffffu;
    static_assert(Kpad % (4 * Threads) == 0 && (Mode == 0 || Mode == 1 || Mode == 5 || Mode == 7 || Mode == 9));
    __shared__ float variance_leaders[Threads / 32];
    __shared__ float2 summary_leaders[Threads / 32];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    const int override_bits = M == 50 && !score_forced_routes && a.forced_bits ? *a.forced_bits : 0;
    const bool forced = override_bits == 2 || override_bits == 4 || override_bits == 6 || override_bits == 8;
    LaneQuad values[Iterations];
    float variance = 0.f;
    #pragma unroll
    for (int i = 0; i < Iterations; ++i) {
        const int col = 4 * (tid + i * Threads);
        values[i] = col < K ? read_quad(a.x, size_t(row) * a.x_stride + col) : LaneQuad{};
        if constexpr (Mode == 1) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) variance = fmaf(values[i].v[j], values[i].v[j], variance);
        }
    }
    float inverse_std = 1.f;
    if constexpr (Mode == 1)
        inverse_std = rsqrtf(reduce_row<Threads, false>(variance, variance_leaders) / K + a.eps);
    float squares = 0.f, peak = 0.f;
    #pragma unroll
    for (int i = 0; i < Iterations; ++i) {
        const int col = 4 * (tid + i * Threads);
        LaneQuad v = col < K ? transform_lane<Mode>(a, values[i], row, col, 0.f, inverse_std) : LaneQuad{};
        if constexpr (HB != 0) {
            if (col < Kpad)
                apply_quad_static<HB>(v.v, lane, a.hadamard_block);
        }
        values[i] = v;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (!forced) squares = fmaf(v.v[j], v.v[j], squares);
            peak = fmaxf(peak, fabsf(v.v[j]));
        }
        if (a.value_out && col < K) {
            const __nv_bfloat162 lo = __floats2bfloat162_rn(v.v[0], v.v[1]);
            const __nv_bfloat162 hi = __floats2bfloat162_rn(v.v[2], v.v[3]);
            static_cast<uint2*>(a.value_out)[(row * K + col) / 4] =
                make_uint2(reinterpret_cast<const unsigned&>(lo), reinterpret_cast<const unsigned&>(hi));
        }
    }
    if (!forced) {
        #pragma unroll
        for (int d = 16; d; d >>= 1) squares += __shfl_down_sync(mask, squares, d);
    }
    peak = __uint_as_float(__reduce_max_sync(mask, __float_as_uint(peak)));
    if (!lane) summary_leaders[tid / 32] = make_float2(squares, peak);
    __syncthreads();
    const float2 summary = lane < Threads / 32 ? summary_leaders[lane] : make_float2(0, 0);
    peak = __uint_as_float(__reduce_max_sync(mask, __float_as_uint(summary.y)));
    const float scale = peak > 0.f ? fmaxf(peak / 127.f, 0x1p-126f) : 1.f;
    if (!tid) static_cast<float*>(a.row_scale)[row] = scale;
    if (forced) {
        if (!row && !tid) *a.route = override_bits;
    } else if (tid < 32) {
        squares = summary.x;
        #pragma unroll
        for (int d = 16; d; d >>= 1) squares += __shfl_down_sync(mask, squares, d);
        // The GEMM reads both the route and packed activations after this
        // kernel completes on the same stream.
        publish_model_row_route(a, squares, peak);
    }
    const float inverse = 1.f / scale;
    #pragma unroll
    for (int i = 0; i < Iterations; ++i) {
        const int word = tid + i * Threads;
        store_mma_word<4, true>(a, row, word, Kpad, values[i].v, inverse);
        if (row < (-M & 15))
            static_cast<uint32_t*>(a.fp8)[emboquant::fp8_fragment_word(M + row, 4 * word, Kpad)] = 0;
    }
}

template<int Threads, int Iterations, bool Fp4, int RowGroups = 1, int Mode = -1, int HB = 0, int Width = 4>
__global__ void model_row_producer(MsProducer a, bool packed_sums) {
    constexpr int cta_threads = Threads * RowGroups;
    static_assert(cta_threads <= 1024 && (Width == 4 || Fp4));
    __shared__ float mean_leaders[cta_threads / 32], variance_leaders[cta_threads / 32], peak_leaders[cta_threads / 32];
    const int warp_offset = threadIdx.y * (Threads / 32);
    __shared__ float2 summary_leaders[cta_threads / 32];
    const int tid = threadIdx.x, kpad = (a.k + 127) / 128 * 128;
    const int mode = Mode < 0 ? a.mode : Mode;
    const bool norm = mode >= 1 && mode <= 3;
    float squares = 0.f, peak = 0.f;
    for (int first = blockIdx.x; first < a.m; first += RowGroups * gridDim.x) {
        const int r = first + threadIdx.y * gridDim.x;
        const bool active = RowGroups == 1 || r < a.m;
        LaneValues<Width> values[Iterations];
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < Iterations; ++i) {
            const int col = Width * (tid + i * Threads);
            const size_t x_col = (mode == 10 || mode == 11) ? size_t(col + (col & ~63)) : size_t(col);
            const auto v = active && col < a.k ? read_lane<Width>(a.x, size_t(r) * a.x_stride + x_col) : LaneValues<Width>{};
            values[i] = v;
            if (norm && mode != 1) {
                #pragma unroll
                for (int j = 0; j < Width; j += 4)
                    sum += (v.v[j] + v.v[j+1]) + (v.v[j+2] + v.v[j+3]);
            }
        }
        float mean = 0.f, inverse_std = 1.f;
        if (norm) {
            if (mode != 1) mean = reduce_row<Threads, false>(sum, mean_leaders + warp_offset) / a.k;
            float variance = 0.f;
            #pragma unroll
            for (int i = 0; i < Iterations; ++i)
                if (Width * (tid + i * Threads) < a.k) {
                    #pragma unroll
                    for (int j = 0; j < Width; ++j) {
                        const float delta = values[i].v[j] - mean;
                        variance = fmaf(delta, delta, variance);
                    }
                }
            inverse_std = rsqrtf(reduce_row<Threads, false>(variance, variance_leaders + warp_offset) / a.k + a.eps);
        }
        float row_peak = 0.f;
        #pragma unroll
        for (int i = 0; i < Iterations; ++i) {
            const int col = Width * (tid + i * Threads);
            LaneValues<Width> v{};
            if (active && col < a.k)
                v = transform_lane<Mode>(a, values[i], r, col, mean, inverse_std);
            if constexpr (HB != 0) {
                if constexpr (Width == 4) {
                    if (active && col < kpad)
                        apply_quad_static<HB>(v.v, tid & 31, a.hadamard_block);
                } else {
                    const unsigned valid = __ballot_sync(0xffffffffu, active && col < kpad);
                    if (active && col < kpad)
                        apply_oct_static<HB>(v.v, tid & 31, a.hadamard_block, valid);
                }
            }
            values[i] = v;
            if (active && col < a.k) {
                #pragma unroll
                for (int j = 0; j < Width; ++j) {
                    squares = fmaf(v.v[j], v.v[j], squares);
                    row_peak = fmaxf(row_peak, fabsf(v.v[j]));
                }
                const size_t word = (size_t(r) * a.k + col) / Width;
                if (a.value_out) store_lane(a.value_out, word, v);
                if (a.gate_out) {
                    const size_t mod = (size_t(a.mod_rows == 1 ? 0 : r) * a.k + col) / Width;
                    using Packed = std::conditional_t<Width == 4, uint2, uint4>;
                    static_cast<Packed*>(a.gate_out)[word] = static_cast<const Packed*>(a.gate)[mod];
                }
            }
        }
        peak = fmaxf(peak, row_peak);
        float inverse = 1.f;
        if constexpr (!Fp4) {
            const float maximum = reduce_row<Threads, true>(row_peak, peak_leaders + warp_offset);
            const float limit = a.fp8_layout >= 2 ? 127.f : 448.f;
            const float scale = maximum > 0.f ? fmaxf(maximum / limit, 0x1p-126f) : 1.f;
            if (active && !tid) static_cast<float*>(a.row_scale)[r] = scale;
            inverse = 1.f / scale;
        } else if (active && packed_sums && tid < 7) {
            store_fp4_sum<true>(a.fp4_group_sums, r, 9 + tid, 16, 0.f);
        }
        #pragma unroll
        for (int i = 0; i < Iterations; ++i) {
            const int word = tid + i * Threads;
            const int col = Width * word;
            if constexpr (Width == 8) {
                const unsigned valid = __ballot_sync(0xffffffffu, active && col < kpad);
                if (active && col < kpad)
                    store_fp4_oct(a, r, col, kpad, values[i], packed_sums, valid);
            } else if (active && col < kpad) {
                if constexpr (Fp4) store_fp4_quad(a, r, col, kpad, values[i], packed_sums);
                else if (a.fp8_layout == 4) store_mma_word<4, true>(a, r, word, kpad, values[i].v, inverse);
                else store_mma_word(a, r, word, kpad, values[i].v, inverse);
            }
        }
        // Protect the leader reads above before a warp starts the same stage on the next row.
        if constexpr (Threads > 32)
            if (first + RowGroups * gridDim.x < a.m && (norm || !Fp4)) __syncthreads();
    }
    const int cta_tid = tid + threadIdx.y * Threads;
    if constexpr (!Fp4) {
        if (a.fp8_layout != 5)
            for (int r = a.m + blockIdx.x; r < (a.m + 15) / 16 * 16; r += gridDim.x)
                for (int c = cta_tid * 4; c < kpad; c += cta_threads * 4)
                    static_cast<uint32_t*>(a.fp8)[emboquant::fp8_fragment_word(r, c, kpad)] = 0;
    }
    constexpr unsigned mask = 0xffffffffu;
    const int lane = tid & 31;
    #pragma unroll
    for (int d = 16; d; d >>= 1) squares += __shfl_down_sync(mask, squares, d);
    peak = __uint_as_float(__reduce_max_sync(mask, __float_as_uint(peak)));
    if (!lane) summary_leaders[cta_tid / 32] = make_float2(squares, peak);
    __syncthreads();
    if (cta_tid >= 32) return;
    const float2 pair = lane < cta_threads / 32 ? summary_leaders[lane] : make_float2(0, 0);
    squares = pair.x;
    #pragma unroll
    for (int d = 16; d; d >>= 1) squares += __shfl_down_sync(mask, squares, d);
    peak = __uint_as_float(__reduce_max_sync(mask, __float_as_uint(pair.y)));
    publish_model_row_route(a, squares, peak);
}
