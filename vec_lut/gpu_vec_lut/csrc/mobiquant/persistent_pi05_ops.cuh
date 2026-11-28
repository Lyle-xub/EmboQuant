// Device operations in the PI0.5 persistent worker. The caller performs a
// grid barrier between tasks. Each function may synchronize its own CTA.
// Activations live in FP32 storage with explicit native BF16 rounding points.

__device__ __forceinline__ const float* p05_input(const Task& task, int slot) {
    return reinterpret_cast<const float*>(task.ptr[slot]);
}

__device__ __forceinline__ float* p05_output(const Task& task, int slot) {
    return reinterpret_cast<float*>(task.ptr[slot]);
}

__device__ __forceinline__ float p05_quantize(float x, int bf16) {
    if (!bf16) return x;
    const unsigned bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) return __uint_as_float(0x7fc00000U);
    return __uint_as_float((bits + 0x7fffU + ((bits >> 16) & 1U)) & 0xffff0000U);
}

__device__ __forceinline__ int p05_thread() {
    return blockIdx.x * blockDim.x + threadIdx.x;
}

__device__ __forceinline__ int p05_stride() {
    return gridDim.x * blockDim.x;
}

// (x, y, out; elements, bf16)
__device__ void p05_add(const Task& task, float*) {
    const float* x = p05_input(task, 0);
    const float* y = p05_input(task, 1);
    float* out = p05_output(task, 2);
    for (int i = p05_thread(); i < task.arg[1]; i += p05_stride())
        out[i] = p05_quantize(x[i] + y[i], task.arg[2]);
}

// (x, out; elements, bf16)
__device__ void p05_copy(const Task& task, float*) {
    const float* x = p05_input(task, 0);
    float* out = p05_output(task, 1);
    for (int i = p05_thread(); i < task.arg[1]; i += p05_stride())
        out[i] = p05_quantize(x[i], task.arg[2]);
}

// (x, out; elements, bf16)
__device__ void p05_silu(const Task& task, float*) {
    const float* x = p05_input(task, 0);
    float* out = p05_output(task, 1);
    for (int i = p05_thread(); i < task.arg[1]; i += p05_stride()) {
        const float value = x[i];
        out[i] = p05_quantize(value / (1.0f + expf(-value)), task.arg[2]);
    }
}

// (x, velocity, out; elements, dt as FP32 bits). x and out may alias.
__device__ void p05_euler(const Task& task, float*) {
    const float* x = p05_input(task, 0);
    const float* velocity = p05_input(task, 1);
    float* out = p05_output(task, 2);
    const float dt = __int_as_float(task.arg[2]);
    for (int i = p05_thread(); i < task.arg[1]; i += p05_stride())
        out[i] = x[i] + dt * velocity[i];
}

__device__ __forceinline__ float p05_warp_sum(float value) {
    for (int shift = 16; shift > 0; shift /= 2)
        value += __shfl_down_sync(0xffffffffU, value, shift);
    return value;
}

__device__ __forceinline__ float p05_warp_max(float value) {
    for (int shift = 16; shift > 0; shift /= 2)
        value = fmaxf(value, __shfl_down_sync(0xffffffffU, value, shift));
    return value;
}

template <bool Max>
__device__ __forceinline__ float p05_block_reduce(float value, float* shared) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const float neutral = Max ? __uint_as_float(0xff800000U) : 0.0f;
    value = Max ? p05_warp_max(value) : p05_warp_sum(value);
    if (lane == 0) shared[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = lane < blockDim.x / 32 ? shared[lane] : neutral;
        value = Max ? p05_warp_max(value) : p05_warp_sum(value);
        if (lane == 0) shared[0] = value;
    }
    __syncthreads();
    value = shared[0];
    __syncthreads();
    return value;
}

// (x, modulation, out; N, K, bf16, eps as FP32 bits)
// modulation is one row of 3*K for the complete action block.
__device__ void p05_norm(const Task& task, float* shared) {
    const float* x = p05_input(task, 0);
    const float* modulation = p05_input(task, 1);
    float* out = p05_output(task, 2);
    const int n = task.arg[1], k = task.arg[2], bf16 = task.arg[3];
    const float eps = __int_as_float(task.arg[4]);
    for (int row = blockIdx.x; row < n; row += gridDim.x) {
        float sum = 0.0f;
        for (int col = threadIdx.x; col < k; col += blockDim.x) {
            const float value = x[row * k + col];
            sum += value * value;
        }
        const float inv = rsqrtf(p05_block_reduce<false>(sum, shared) / k + eps);
        for (int col = threadIdx.x; col < k; col += blockDim.x) {
            const int i = row * k + col;
            const float value = x[i] * inv;
            out[i] = p05_quantize(value * (1.0f + modulation[col]) + modulation[k + col], bf16);
        }
    }
}

// (residual, update, modulation, out; N, K, bf16)
// Match the separate multiplication and addition BF16 rounding boundaries.
__device__ void p05_residual(const Task& task, float*) {
    const float* residual = p05_input(task, 0);
    const float* update = p05_input(task, 1);
    const float* modulation = p05_input(task, 2);
    float* out = p05_output(task, 3);
    const int n = task.arg[1], k = task.arg[2], bf16 = task.arg[3];
    for (int i = p05_thread(); i < n * k; i += p05_stride()) {
        const float gate = p05_quantize(modulation[2 * k + i % k], bf16);
        const float product = p05_quantize(update[i] * gate, bf16);
        out[i] = p05_quantize(residual[i] + product, bf16);
    }
}

// (gate, up, out; elements, bf16)
__device__ void p05_gelu(const Task& task, float*) {
    const float* gate = p05_input(task, 0);
    const float* up = p05_input(task, 1);
    float* out = p05_output(task, 2);
    const int bf16 = task.arg[2];
    for (int i = p05_thread(); i < task.arg[1]; i += p05_stride()) {
        const float x = gate[i];
        const float x_cube = x * x * x;
        const float z = 0.7978845608028654f * (x + 0.044715f * x_cube);
        const float act = p05_quantize(0.5f * x * (1.0f + tanhf(z)), bf16);
        out[i] = p05_quantize(act * up[i], bf16);
    }
}

// (x, selected cos_sin, out; N, H, D, bf16). Selected cos/sin is [N,D].
// One thread owns both channels of a split-half rotation. x may equal out.
__device__ void p05_rope(const Task& task, float*) {
    const float* x = p05_input(task, 0);
    const float* cos_sin = p05_input(task, 1);
    float* out = p05_output(task, 2);
    const int n = task.arg[1], heads = task.arg[2], d = task.arg[3], bf16 = task.arg[4];
    const int half = d / 2;
    for (int i = p05_thread(); i < n * heads * half; i += p05_stride()) {
        const int vector = i / half, channel = i % half;
        const int row = vector / heads, slot = vector * d + channel;
        const float c = cos_sin[row * d + channel];
        const float s = cos_sin[row * d + half + channel];
        const float a = x[slot], b = x[slot + half];
        out[slot] = p05_quantize(a * c - b * s, bf16);
        out[slot + half] = p05_quantize(b * c + a * s, bf16);
    }
}

// (q, suffix_k, prefix_k, scores, optional_prefix_pad;
//  N, H, KVH, D, P, scale as FP32 bits)
// Scores and probabilities are [N,H,P+N]. One warp owns each dot product.
__device__ void p05_score(const Task& task, float*) {
    const float* q = p05_input(task, 0);
    const float* suffix = p05_input(task, 1);
    const float* prefix = p05_input(task, 2);
    float* scores = p05_output(task, 3);
    const auto* pad = reinterpret_cast<const unsigned char*>(task.ptr[4]);
    const int n = task.arg[1], h = task.arg[2], kv_h = task.arg[3];
    const int d = task.arg[4], p = task.arg[5], total = p + n;
    const float scale = __int_as_float(task.arg[6]);
    const int lane = threadIdx.x % 32;
    for (int i = p05_thread() / 32; i < n * h * total; i += p05_stride() / 32) {
        const int row = i / total, pos = i % total;
        if (pos < p && pad && !pad[pos]) {
            if (lane == 0) scores[i] = __uint_as_float(0xff7fffffU);
            continue;
        }
        const int kv_head = (row % h) / (h / kv_h);
        const float* q_row = q + row * d;
        const float* k_row = pos < p ? prefix + (pos * kv_h + kv_head) * d
                                    : suffix + ((pos - p) * kv_h + kv_head) * d;
        float dot = 0.0f;
        for (int col = lane; col < d; col += 32) dot += q_row[col] * k_row[col];
        dot = p05_warp_sum(dot);
        if (lane == 0) scores[i] = dot * scale;
    }
}

// (scores, out; N*H, P+N, bf16). scores may equal out.
__device__ void p05_softmax(const Task& task, float* shared) {
    const float* scores = p05_input(task, 0);
    float* out = p05_output(task, 1);
    const int rows = task.arg[1], cols = task.arg[2], bf16 = task.arg[3];
    const float masked = __uint_as_float(0xff7fffffU);
    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        float maximum = masked;
        for (int col = threadIdx.x; col < cols; col += blockDim.x)
            maximum = fmaxf(maximum, scores[row * cols + col]);
        maximum = p05_block_reduce<true>(maximum, shared);
        float sum = 0.0f;
        for (int col = threadIdx.x; col < cols; col += blockDim.x) {
            const int i = row * cols + col;
            const float value = scores[i] == masked ? 0.0f : expf(scores[i] - maximum);
            out[i] = value;
            sum += value;
        }
        sum = p05_block_reduce<false>(sum, shared);
        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        for (int col = threadIdx.x; col < cols; col += blockDim.x) {
            const int i = row * cols + col;
            out[i] = p05_quantize(out[i] * inv, bf16);
        }
    }
}

// (probabilities, suffix_v, prefix_v, out; N, H, KVH, D, P, bf16)
__device__ void p05_av(const Task& task, float*) {
    const float* prob = p05_input(task, 0);
    const float* suffix = p05_input(task, 1);
    const float* prefix = p05_input(task, 2);
    float* out = p05_output(task, 3);
    const int n = task.arg[1], h = task.arg[2], kv_h = task.arg[3];
    const int d = task.arg[4], p = task.arg[5], bf16 = task.arg[6], total = p + n;
    for (int i = p05_thread(); i < n * h * d; i += p05_stride()) {
        const int row = i / d, channel = i % d, kv_head = (row % h) / (h / kv_h);
        const float* weights = prob + row * total;
        const int col = kv_head * d + channel;
        float sum = 0.0f;
        for (int pos = 0; pos < p; ++pos)
            sum += weights[pos] * prefix[pos * kv_h * d + col];
        for (int pos = 0; pos < n; ++pos)
            sum += weights[p + pos] * suffix[pos * kv_h * d + col];
        out[i] = p05_quantize(sum, bf16);
    }
}
