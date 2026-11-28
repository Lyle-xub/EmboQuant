// Packed MoBiQuant arithmetic for a resident, grid-stride task dispatcher.
// Task arg[0] is the opcode. Activation buffers are row-major float arrays.
// All projection CTAs have 128 threads and 512 floats of shared scratch.

__device__ __forceinline__ float p05_direct_warp_sum(float x) {
    for (int offset = 16; offset; offset >>= 1)
        x += __shfl_down_sync(0xffffffffu, x, offset);
    return x;
}

__device__ __forceinline__ float p05_direct_round_bf16(float x) {
    unsigned bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return __uint_as_float((bits & 0x80000000u) | 0x7fc00000u);
    return __uint_as_float((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}

// ptr=[X, row_rms], arg=[op, N, K]. Each CTA reduces one row at a time.
__device__ __forceinline__ void p05_rms(const Task& task, float* scratch) {
    const auto* x = reinterpret_cast<const float*>(task.ptr[0]);
    auto* rms = reinterpret_cast<float*>(task.ptr[1]);
    const int n = task.arg[1], k = task.arg[2];
    const int thread = threadIdx.x, lane = thread & 31, warp = thread / 32;
    for (int row = blockIdx.x; row < n; row += gridDim.x) {
        float sum = 0.0f;
        for (int feature = thread; feature < k; feature += 128) {
            const float value = x[row * k + feature];
            sum += value * value;
        }
        sum = p05_direct_warp_sum(sum);
        if (lane == 0) scratch[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            sum = p05_direct_warp_sum(lane < 4 ? scratch[lane] : 0.0f);
            if (lane == 0) rms[row] = sqrtf(sum / k);
        }
        __syncthreads();
    }
}

// ptr=[row_rms, mask], arg=[op, N]. Stable population variance over N rows.
// Inference uses nested 2/4/6/8-bit prefixes and always enables slice zero.
__device__ __forceinline__ void p05_mask(const Task& task, float* scratch) {
    if (blockIdx.x != 0) return;
    const auto* rms = reinterpret_cast<const float*>(task.ptr[0]);
    auto* mask = reinterpret_cast<unsigned char*>(task.ptr[1]);
    const int n = task.arg[1];
    if (threadIdx.x == 0) {
        float mean = 0.0f, m2 = 0.0f;
        for (int row = 0; row < n; ++row) {
            const float value = rms[row];
            const float delta = value - mean;
            mean += delta / (row + 1);
            m2 += delta * (value - mean);
        }
        const float variance = m2 / n;
        scratch[0] = mean;
        scratch[1] = n > 1 && isfinite(variance) && variance > 1e-12f ? rsqrtf(variance) : 0.0f;
    }
    __syncthreads();
    for (int row = threadIdx.x; row < n; row += 128) {
        const float rstd = scratch[1];
        const float score = (rms[row] - scratch[0]) * rstd;
        const bool all = rstd == 0.0f;
        mask[4 * row] = 1;
        mask[4 * row + 1] = all || score > -0.75f;
        mask[4 * row + 2] = all || score > 0.0f;
        mask[4 * row + 3] = all || score > 0.75f;
    }
}

// ptr=[X, codes, scales, offsets, bias_or_null, mask_or_null, Y].
// arg=[op,N,K,M,E,round_bf16]. Codes are uint8[E,ceil(K/4),M],
// affine parameters float[E,ceil(K/128),M], and mask uint8[N,4].
__device__ __forceinline__ void p05_direct(const Task& task, float* tile) {
    constexpr int qg = 128, digits = 4;
    const auto* x = reinterpret_cast<const float*>(task.ptr[0]);
    const auto* codes = reinterpret_cast<const unsigned char*>(task.ptr[1]);
    const auto* scales = reinterpret_cast<const float*>(task.ptr[2]);
    const auto* offsets = reinterpret_cast<const float*>(task.ptr[3]);
    const auto* bias = reinterpret_cast<const float*>(task.ptr[4]);
    const auto* mask = reinterpret_cast<const unsigned char*>(task.ptr[5]);
    auto* y = reinterpret_cast<float*>(task.ptr[6]);
    const int n = task.arg[1], k = task.arg[2], m = task.arg[3];
    #if PI05_LAYER_CACHE
    const int slices = *reinterpret_cast<const int*>(task.ptr[7]);
    #else
    const int slices = task.arg[4];
    #endif
    const bool bf16 = task.arg[5] != 0;
    const int packed_k = (k + digits - 1) / digits, groups = (k + qg - 1) / qg;
    const int columns = (m + 31) / 32, logical_ctas = ((n + 3) / 4) * columns;
    const int thread = threadIdx.x, lane = thread & 31, warp = thread / 32;
    for (int work = blockIdx.x; work < logical_ctas; work += gridDim.x) {
        const int row0 = (work / columns) * 4;
        const int row = row0 + warp, col = (work % columns) * 32 + lane;
        const bool valid = row < n && col < m;
        unsigned active = 0;
        if (row < n) {
            for (int e = 0; e < slices; ++e)
                if (!mask || mask[4 * row + e]) active |= 1u << e;
        }
        float accum = valid && bias ? bias[col] : 0.0f;
        for (int b = 0; b < groups; ++b) {
            const int first = b * qg;
            #pragma unroll
            for (int i = thread; i < 4 * qg; i += 128) {
                const int token = row0 + i / qg, feature = first + i % qg;
                tile[i] = token < n && feature < k ? x[token * k + feature] : 0.0f;
            }
            __syncthreads();
            const float* local_x = tile + warp * qg;
            // Use the original serial FP32 sum order, computed by one lane.
            float xsum = 0.0f;
            if (lane == 0 && row < n) {
                for (int j = 0; j < qg && first + j < k; ++j) xsum += local_x[j];
            }
            xsum = __shfl_sync(0xffffffffu, xsum, 0);
            if (valid) {
                const int packed_first = first / digits;
                const int available = min(qg / digits, packed_k - packed_first);
                for (int e = 0; e < slices; ++e) {
                    if (!(active & (1u << e))) continue;
                    const auto* code = codes + (e * packed_k + packed_first) * m + col;
                    float raw = 0.0f;
                    for (int t = 0; t < available; ++t) {
                        const unsigned bits = code[t * m];
                        float v = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < digits; ++j)
                            v += float((bits >> (2 * j)) & 3u) * local_x[t * digits + j];
                        raw += v;
                    }
                    const int metadata = (e * groups + b) * m + col;
                    accum += scales[metadata] * raw + offsets[metadata] * xsum;
                }
            }
            __syncthreads();
        }
        if (valid) y[row * m + col] = bf16 ? p05_direct_round_bf16(accum) : accum;
    }
}

#if PI05_FIXED8_NAIVE
// ptr=[X, XT], arg=[op,N,K]. Match the standalone projection's input layout.
__device__ __forceinline__ void p05_transpose(const Task& task) {
    const auto* x = reinterpret_cast<const float*>(task.ptr[0]);
    auto* xt = reinterpret_cast<float*>(task.ptr[1]);
    const int n = task.arg[1], k = task.arg[2];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * k; i += gridDim.x * blockDim.x) {
        const int row = i / k, feature = i % k;
        xt[feature * n + row] = x[i];
    }
}

// Same arithmetic and token-fast output indexing as standalone amv_direct.
// ptr=[XT,codes,scales,offsets,bias_or_null,unused,Y]. XT is [K,N], and
// scale/offset metadata is [E,M,ceil(K/128)]. The host fixes E to four.
__device__ __forceinline__ void p05_naive_direct(const Task& task) {
    constexpr int qg = 128, digits = 4;
    const auto* xt = reinterpret_cast<const float*>(task.ptr[0]);
    const auto* codes = reinterpret_cast<const unsigned char*>(task.ptr[1]);
    const auto* scales = reinterpret_cast<const float*>(task.ptr[2]);
    const auto* offsets = reinterpret_cast<const float*>(task.ptr[3]);
    const auto* bias = reinterpret_cast<const float*>(task.ptr[4]);
    auto* y = reinterpret_cast<float*>(task.ptr[6]);
    const int n = task.arg[1], k = task.arg[2], m = task.arg[3], slices = task.arg[4];
    const bool bf16 = task.arg[5] != 0;
    const int packed_k = (k + digits - 1) / digits, groups = (k + qg - 1) / qg;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * m; i += gridDim.x * blockDim.x) {
        const int row = i % n, col = i / n;
        float accum = bias ? bias[col] : 0.0f;
        for (int b = 0; b < groups; ++b) {
            const int first = b * qg, end = min(first + qg, k);
            float xsum = 0.0f;
            for (int feature = first; feature < end; ++feature) xsum += xt[feature * n + row];
            for (int e = 0; e < slices; ++e) {
                float raw = 0.0f;
                for (int t = first / digits; t < (first + qg) / digits && t < packed_k; ++t) {
                    const unsigned bits = codes[(e * packed_k + t) * m + col];
                    float v = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < digits; ++j) {
                        const int feature = t * digits + j;
                        if (feature < k) v += float((bits >> (2 * j)) & 3u) * xt[feature * n + row];
                    }
                    raw += v;
                }
                const int metadata = (e * m + col) * groups + b;
                accum += scales[metadata] * raw + offsets[metadata] * xsum;
            }
        }
        y[row * m + col] = bf16 ? p05_direct_round_bf16(accum) : accum;
    }
}
#endif
