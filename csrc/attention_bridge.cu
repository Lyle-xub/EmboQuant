#include "emboquant/runtime_api.h"
#include "../third_party/flashrt/vision/resize_norm.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <memory>
#include <new>
#include "smolvla_attention.cuh"

namespace {
using bf16 = __nv_bfloat16;

// Pair arithmetic adapted from FlashRT rope_neox_qk_bf16.cu. K and V are
// written directly to their final cache slot; Q may be updated in place.
__global__ void rope_cache(const bf16 *q, const bf16 *k, const bf16 *v, const bf16 *ct,
                           const bf16 *st, bf16 *out, bf16 *kc, bf16 *vc, int qh, int kh, int d,
                           int offset, bool adjacent, int qrs, int krs, int vrs, int ors) {
    int r = blockIdx.x, h = blockIdx.y;
    bool query = h < qh;
    int head = query ? h : h - qh;
    size_t i = size_t(r) * (query ? qrs : krs) + head * d;
    size_t vi = size_t(r) * vrs + head * d;
    size_t j = query ? size_t(r) * ors + head * d : (size_t(r + offset) * kh + head) * d;
    auto src = query ? q : k;
    auto dst = query ? out : kc;
    for (int c = threadIdx.x; c < d / 2; c += blockDim.x) {
        int u = adjacent ? 2 * c : c, w = adjacent ? u + 1 : c + d / 2;
        float a = float(src[i + u]), b = float(src[i + w]);
        float co = float(ct[size_t(r) * (d / 2) + c]), si = float(st[size_t(r) * (d / 2) + c]);
        dst[j + u] = __float2bfloat16_rn(a * co - b * si);
        dst[j + w] = __float2bfloat16_rn(b * co + a * si);
        if (!query) {
            vc[j + u] = v[vi + u];
            vc[j + w] = v[vi + w];
        }
    }
}

// Qwen3 normalizes in float and rounds twice in BF16 before the RoPE pair.
// One warp owns a head. Q, K and V can be views into one fused QKV output.
__global__ void qwen_qk_rope(const bf16 *q, const bf16 *k, const bf16 *v,
                             const bf16 *qw, const bf16 *kw, const bf16 *ct, const bf16 *st,
                             bf16 *out, bf16 *kc, bf16 *vc, int rows, int qrs, int krs, int vrs) {
    constexpr int qh = 16, kh = 8, d = 128;
    int id = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int row = id / (qh + kh), head = id % (qh + kh), lane = threadIdx.x % 32;
    if (row >= rows) return;
    bool query = head < qh;
    if (!query) head -= qh;
    const bf16 *src = (query ? q : k) + size_t(row) * (query ? qrs : krs) + head * d;
    const bf16 *w = query ? qw : kw;
    bf16 *dst = (query ? out : kc) + (size_t(row) * (query ? qh : kh) + head) * d;
    float x[4], sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] = float(src[lane + j * 32]);
        sum += x[j] * x[j];
    }
    #pragma unroll
    for (int delta = 16; delta; delta /= 2)
        sum += __shfl_xor_sync(0xffffffff, sum, delta);
    float inv = rsqrtf(sum / d + 1e-6f);
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        x[j] = float(__float2bfloat16_rn(float(__float2bfloat16_rn(x[j] * inv)) *
                                         float(w[lane + j * 32])));
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int c = lane + j * 32;
        float co = float(ct[row * 64 + c]), si = float(st[row * 64 + c]);
        dst[c] = __float2bfloat16_rn(x[j] * co - x[j+2] * si);
        dst[c+64] = __float2bfloat16_rn(x[j+2] * co + x[j] * si);
        if (!query) {
            vc[(size_t(row) * kh + head) * d + c] = v[size_t(row) * vrs + head*d + c];
            vc[(size_t(row) * kh + head) * d + c+64] = v[size_t(row) * vrs + head*d + c+64];
        }
    }
}

// Preserve the native FP32 rounding boundaries of CFG and DDIM in registers.
__global__ void cogact_ddim(const bf16 *eps, const float *sample, float *out,
                            float inv, float inv_minus_one, float sqrt_prev, float sigma_prev) {
    int i = threadIdx.x;
    if (i >= 16*7) return;
    float cond = float(eps[7+i]), uncond = float(eps[17*7 + 7+i]);
    float guided = __fadd_rn(uncond, __fmul_rn(1.5f, cond - uncond));
    float scaled = __fmul_rn(inv, sample[i]);
    float pred = __fsub_rn(scaled, __fmul_rn(inv_minus_one, guided));
    // ATen scalar division multiplies by the rounded reciprocal.
    float reconstructed = __fmul_rn(__fsub_rn(scaled, pred), __frcp_rn(inv_minus_one));
    out[i] = __fadd_rn(__fmul_rn(sqrt_prev, pred), __fmul_rn(sigma_prev, reconstructed));
}

// LayerScale in the reference graph rounds the product before the residual.
__global__ void bf16_scaled_residual(const bf16 *x, const bf16 *branch, const bf16 *gamma,
                                     bf16 *out, int elements, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements)
        out[i] = __hadd_rn(x[i], __hmul_rn(branch[i], gamma[i % width]));
}

// FlashRT vla_preprocess.cu uses a Catmull-Rom kernel with renormalized
// border taps. Source normalization and HWC-to-CHW are folded into this pass.
__device__ inline float cubic(float x) {
    constexpr float a = -.5f;
    x = fabsf(x);
    if (x <= 1)
        return ((a + 2) * x - (a + 3)) * x * x + 1;
    return x < 2 ? (((x - 5) * x + 8) * x - 4) * a : 0;
}
__global__ void bicubic(const uint8_t *in, bf16 *out, int n, int h, int w, int oh, int ow) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(n) * oh * ow;
    for (; i < total; i += size_t(blockDim.x) * gridDim.x) {
        int x = i % ow, y = i / ow % oh, view = i / (size_t(ow) * oh);
        float cy = (y + .5f) * h / oh - .5f, cx = (x + .5f) * w / ow - .5f;
        int y0 = int(floorf(cy)), x0 = int(floorf(cx));
        float rgb[3] = {}, weight = 0;
        for (int iy = max(0, y0 - 1); iy <= min(h - 1, y0 + 2); ++iy)
            for (int ix = max(0, x0 - 1); ix <= min(w - 1, x0 + 2); ++ix) {
                float tap = cubic(iy - cy) * cubic(ix - cx);
                for (int c = 0; c < 3; ++c)
                    rgb[c] += in[((size_t(view) * h + iy) * w + ix) * 3 + c] * tap;
                weight += tap;
            }
        for (int c = 0; c < 3; ++c)
            out[((size_t(view) * 3 + c) * oh + y) * ow + x] =
                __float2bfloat16_rn(rgb[c] / weight / 127.5f - 1.f);
    }
}

// Pillow's RGB8 bicubic downsample rounds/clamps both separable passes.
// Each 256 -> 224 destination has at most five live Catmull-Rom taps.
// Coefficient record: first source pixel followed by five signed Q22 taps.
__device__ inline int pil_clip(int sum) {
    return min(255, max(0, (sum + (1 << 21)) >> 22));
}
__global__ void pil_cogact_pixels(const uint8_t *input, const int *coeffs, bf16 *dino,
                                  bf16 *siglip) {
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= 224 * 224)
        return;
    const int *wx = coeffs + 6 * (pixel % 224);
    const int *wy = coeffs + 6 * (pixel / 224);
    const float means[] = {.485f, .456f, .406f};
    const float stds[] = {.229f, .224f, .225f};
    for (int c = 0; c < 3; ++c) {
        int vertical = 0;
        for (int y = 0; y < 5; ++y) {
            if (!wy[y + 1])
                continue;
            int horizontal = 0;
            for (int x = 0; x < 5; ++x) {
                if (wx[x + 1])
                    horizontal += wx[x + 1] *
                        input[((wy[0] + y) * 256 + wx[0] + x) * 3 + c];
            }
            vertical += wy[y + 1] * pil_clip(horizontal);
        }
        float value = __fdiv_rn(float(pil_clip(vertical)), 255.f);
        dino[c * 224 * 224 + pixel] = __float2bfloat16_rn(__fdiv_rn(value - means[c], stds[c]));
        siglip[c * 224 * 224 + pixel] = __float2bfloat16_rn((value - .5f) * 2.f);
    }
}
// Single-query NeoX RoPE + exact causal attention for the terminal language
// block (`_language_tail`). Four warps per head split the key sequence `0..pos`
// in registers and merge online-softmax states once through shared memory.
template <int D>
__global__ void tail_rope_attention(const bf16 *q, const bf16 *k, const bf16 *v,
                                    const bf16 *ct, const bf16 *st, const int64_t *query_pos,
                                    bf16 *out, int rows, int qh, int kh, int qrs, int krs, int vrs) {
    static_assert(D == 64 || D == 128 || D == 256);
    constexpr int half_d = D / 2;
    constexpr int pairs_per_lane = half_d / 32;
    constexpr int vals_per_lane = D / 32;
    constexpr int warps = 4;
    __shared__ float sm_m[warps];
    __shared__ float sm_l[warps];
    __shared__ float sm_acc[warps][D];

    const int tid = threadIdx.x, warp = tid / 32, lane = tid & 31;
    const int head = blockIdx.x;
    const int kv_head = head / (qh / kh);
    const int pos = max(0, min(rows - 1, int(*query_pos)));
    const float scale = rsqrtf(float(D));

    const bf16 *qh_ptr = q + size_t(head) * D;
    const bf16 *q_cos = ct + size_t(pos) * half_d;
    const bf16 *q_sin = st + size_t(pos) * half_d;
    float qr[vals_per_lane];
#pragma unroll
    for (int j = 0; j < pairs_per_lane; ++j) {
        const int c = lane + j * 32;
        const float qa = float(qh_ptr[c]);
        const float qb = float(qh_ptr[c + half_d]);
        const float co = float(q_cos[c]);
        const float si = float(q_sin[c]);
        qr[j] = float(__float2bfloat16_rn(qa * co - qb * si));
        qr[j + pairs_per_lane] = float(__float2bfloat16_rn(qb * co + qa * si));
    }

    float m_i = -INFINITY;
    float l_i = 0.f;
    float acc[vals_per_lane]{};

    for (int t = warp; t <= pos; t += warps) {
        const bf16 *kh_ptr = k + size_t(t) * krs + size_t(kv_head) * D;
        const bf16 *vh_ptr = v + size_t(t) * vrs + size_t(kv_head) * D;
        const bf16 *k_cos = ct + size_t(t) * half_d;
        const bf16 *k_sin = st + size_t(t) * half_d;
        float dot = 0.f;
#pragma unroll
        for (int j = 0; j < pairs_per_lane; ++j) {
            const int c = lane + j * 32;
            const float ka = float(kh_ptr[c]);
            const float kb = float(kh_ptr[c + half_d]);
            const float co = float(k_cos[c]);
            const float si = float(k_sin[c]);
            const float kr0 = float(__float2bfloat16_rn(ka * co - kb * si));
            const float kr1 = float(__float2bfloat16_rn(kb * co + ka * si));
            dot = fmaf(qr[j], kr0, dot);
            dot = fmaf(qr[j + pairs_per_lane], kr1, dot);
        }
#pragma unroll
        for (int delta = 16; delta; delta >>= 1)
            dot += __shfl_xor_sync(0xffffffffu, dot, delta);
        const float score = dot * scale;
        const float m_new = fmaxf(m_i, score);
        const float alpha = m_i == -INFINITY ? 0.f : expf(m_i - m_new);
        const float p = expf(score - m_new);
        l_i = fmaf(l_i, alpha, p);
        m_i = m_new;
#pragma unroll
        for (int j = 0; j < pairs_per_lane; ++j) {
            const int c = lane + j * 32;
            acc[j] = fmaf(acc[j], alpha, p * float(vh_ptr[c]));
            acc[j + pairs_per_lane] = fmaf(acc[j + pairs_per_lane], alpha, p * float(vh_ptr[c + half_d]));
        }
    }

    if (lane == 0) {
        sm_m[warp] = m_i;
        sm_l[warp] = l_i;
    }
#pragma unroll
    for (int j = 0; j < pairs_per_lane; ++j) {
        const int c = lane + j * 32;
        sm_acc[warp][c] = acc[j];
        sm_acc[warp][c + half_d] = acc[j + pairs_per_lane];
    }
    __syncthreads();

    float m_max = -INFINITY;
#pragma unroll
    for (int w = 0; w < warps; ++w)
        if (sm_l[w] > 0.f) m_max = fmaxf(m_max, sm_m[w]);

    float l_sum = 0.f;
#pragma unroll
    for (int w = 0; w < warps; ++w)
        if (sm_l[w] > 0.f) l_sum += sm_l[w] * expf(sm_m[w] - m_max);
    const float inv_l = l_sum > 0.f ? 1.f / l_sum : 0.f;

    bf16 *out_ptr = out + size_t(head) * D;
    for (int idx = tid; idx < D; idx += warps * 32) {
        float val = 0.f;
#pragma unroll
        for (int w = 0; w < warps; ++w)
            if (sm_l[w] > 0.f) val = fmaf(sm_acc[w][idx], expf(sm_m[w] - m_max), val);
        out_ptr[idx] = __float2bfloat16_rn(val * inv_l);
    }
}
} // namespace
extern "C" int ms_qwen_qk_rope(const void *q, const void *k, const void *v, const void *qw,
                               const void *kw, const void *cos, const void *sin, void *out,
                               void *kc, void *vc, int rows, int qrs, int krs, int vrs, void *stream) {
    if (!q || !k || !v || !qw || !kw || !cos || !sin || !out || !kc || !vc ||
        rows < 1 || rows > INT_MAX / 64 || qrs < 2048 || krs < 1024 || vrs < 1024)
        return cudaErrorInvalidValue;
    qwen_qk_rope<<<rows * 6, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        (const bf16*)q, (const bf16*)k, (const bf16*)v, (const bf16*)qw, (const bf16*)kw,
        (const bf16*)cos, (const bf16*)sin, (bf16*)out, (bf16*)kc, (bf16*)vc, rows, qrs, krs, vrs);
    return cudaGetLastError();
}
extern "C" int ms_cogact_ddim(const void *eps, const float *sample, float *out,
                              float inv, float inv_minus_one, float sqrt_prev, float sigma_prev,
                              void *stream) {
    if (!eps || !sample || !out || !(inv_minus_one > 0.f)) return cudaErrorInvalidValue;
    cogact_ddim<<<1, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        (const bf16*)eps, sample, out, inv, inv_minus_one, sqrt_prev, sigma_prev);
    return cudaGetLastError();
}
extern "C" int ms_bf16_scaled_residual(const void *x, const void *branch, const void *gamma,
                                       void *out, int rows, int width, void *stream) {
    if (!x || !branch || !gamma || !out || rows <= 0 || width <= 0 || rows > (INT_MAX-255)/width)
        return cudaErrorInvalidValue;
    bf16_scaled_residual<<<(rows * width + 255)/256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        (const bf16*)x, (const bf16*)branch, (const bf16*)gamma, (bf16*)out, rows * width, width);
    return cudaGetLastError();
}
extern "C" int ms_cogact_pixels(const void *in, const int *coeffs, void *dino, void *siglip,
                                void *stream) {
    if (!in || !coeffs || !dino || !siglip || dino == siglip)
        return cudaErrorInvalidValue;
    pil_cogact_pixels<<<196, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t *>(in), coeffs, static_cast<bf16 *>(dino),
        static_cast<bf16 *>(siglip));
    return cudaGetLastError();
}
extern "C" int ms_rope_kv(const void *q, const void *k, const void *v, const void *cos,
                          const void *sin, void *out, void *kc, void *vc, int rows, int qh, int kh,
                          int d, int offset, int capacity, int interleaved, int qrs, int krs,
                          int vrs, int ors, void *stream) {
    if (!q || !k || !v || !cos || !sin || !out || !kc || !vc || rows < 1 || qh < 1 || kh < 1 ||
        int64_t(qh) + kh > 65535 || d < 2 || d % 2 || offset < 0 || rows > capacity - offset ||
        qrs < int64_t(qh) * d || ors < int64_t(qh) * d || krs < int64_t(kh) * d ||
        vrs < int64_t(kh) * d)
        return cudaErrorInvalidValue;
    rope_cache<<<dim3(rows, qh + kh), std::min(d / 2, 256), 0, static_cast<cudaStream_t>(stream)>>>(
        (const bf16 *)q, (const bf16 *)k, (const bf16 *)v, (const bf16 *)cos, (const bf16 *)sin,
        (bf16 *)out, (bf16 *)kc, (bf16 *)vc, qh, kh, d, offset, interleaved, qrs, krs, vrs, ors);
    return cudaGetLastError();
}

template <smolvla_attention::Mode Mode>
static cudaError_t launch_smolvla_expert_attention(smolvla_attention::Arguments args, cudaStream_t stream) {
    using namespace smolvla_attention;
    constexpr int partitions = 4;
    constexpr int shared = dynamic_shared_bytes<Mode, 1, partitions>();
    auto kernel = forward<Mode, 1, partitions>;
    cudaError_t rc = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared);
    if (rc != cudaSuccess)
        return rc;
    kernel<<<dim3(kv_heads, 4), 3 * partitions * 32, shared, stream>>>(args);
    return cudaGetLastError();
}

extern "C" int ms_smolvla_attention(const void *q, const void *k, const void *v, const float *cos,
                                   const float *sin, const void *valid, void *kc, void *vc, void *out,
                                   int mode, int qrs, int krs, int vrs, void *stream) {
    using namespace smolvla_attention;
    using smolvla_attention::bf16;
    if (!q || !cos || !sin || !valid || !kc || !vc || !out || qrs < q_heads * dim || qrs % 8 ||
        mode < Prefix || mode > Cross ||
        (mode != Cross && (!k || !v || krs < kv_heads * dim || vrs < kv_heads * dim || krs % 8 || vrs % 8)))
        return cudaErrorInvalidValue;
    if ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) | reinterpret_cast<uintptr_t>(v) |
         reinterpret_cast<uintptr_t>(kc) | reinterpret_cast<uintptr_t>(vc) | reinterpret_cast<uintptr_t>(out)) & 15)
        return cudaErrorInvalidValue;
    Arguments args{(const bf16 *)q, (const bf16 *)k, (const bf16 *)v, cos, sin, (const uint8_t *)valid,
                   (bf16 *)kc, (bf16 *)vc, (bf16 *)out, qrs, krs, vrs};
    auto s = static_cast<cudaStream_t>(stream);
    if (mode == Prefix) {
        forward<Prefix, 2><<<dim3(kv_heads, 6), 192, 0, s>>>(args);
        return cudaGetLastError();
    }
    return mode == Self ? launch_smolvla_expert_attention<Self>(args, s)
                        : launch_smolvla_expert_attention<Cross>(args, s);
}

template <bool Expand>
static int launch_smolvla_prefix_rope(const void *q, const void *k, const void *v, const float *cos,
                                      const float *sin, void *kc, void *vc, void *out,
                                      void *expanded_k, void *expanded_v, int qrs, int krs, int vrs,
                                      void *stream) {
    using namespace smolvla_attention;
    using smolvla_attention::bf16;
    constexpr int warps = 8;
    if (!q || !k || !v || !cos || !sin || !kc || !vc || !out ||
        (Expand && (!expanded_k || !expanded_v)) ||
        qrs < q_heads * dim || krs < kv_heads * dim || vrs < kv_heads * dim)
        return cudaErrorInvalidValue;
    Arguments args{(const bf16 *)q, (const bf16 *)k, (const bf16 *)v, cos, sin, nullptr,
                   (bf16 *)kc, (bf16 *)vc, (bf16 *)out, qrs, krs, vrs};
    prefix_rope<Expand><<<(prefix_rows * (q_heads + kv_heads) + warps - 1) / warps, warps * 32,
                         0, static_cast<cudaStream_t>(stream)>>>(args, (bf16 *)expanded_k, (bf16 *)expanded_v);
    return cudaGetLastError();
}

extern "C" int ms_smolvla_prefix_rope(const void *q, const void *k, const void *v, const float *cos,
                                     const float *sin, void *kc, void *vc, void *out,
                                     int qrs, int krs, int vrs, void *stream) {
    return launch_smolvla_prefix_rope<false>(q, k, v, cos, sin, kc, vc, out, nullptr, nullptr,
                                             qrs, krs, vrs, stream);
}

extern "C" int ms_smolvla_prefix_rope_expand(const void *q, const void *k, const void *v, const float *cos,
                                            const float *sin, void *kc, void *vc, void *out,
                                            void *expanded_k, void *expanded_v,
                                            int qrs, int krs, int vrs, void *stream) {
    return launch_smolvla_prefix_rope<true>(q, k, v, cos, sin, kc, vc, out, expanded_k, expanded_v,
                                            qrs, krs, vrs, stream);
}

extern "C" int ms_resize_normalize(const void *in, void *out, int n, int h, int w, int oh, int ow,
                                   int use_cubic, void *stream) {
    if (!in || !out || std::min({n, h, w, oh, ow}) <= 0 || int64_t(h) * w > INT_MAX / 3 ||
        int64_t(oh) * ow > INT_MAX / 3)
        return cudaErrorInvalidValue;
    auto s = static_cast<cudaStream_t>(stream);
    if (use_cubic)
        bicubic<<<std::min<size_t>(65535, (size_t(n) * oh * ow + 255) / 256), 256, 0, s>>>(
            (const uint8_t *)in, (bf16 *)out, n, h, w, oh, ow);
    else
        flash_rt::kernels::resize_norm_u8_hwc_to_bf16_chw((const uint8_t *)in, (bf16 *)out, n, h, w,
                                                          oh, ow, s);
    return cudaGetLastError();
}

extern "C" int ms_l2_setup(size_t requested, size_t *reserved, size_t *window) {
    if (!reserved || !window)
        return cudaErrorInvalidValue;
    int device = 0, cap = 0, max_window = 0;
    auto status = cudaGetDevice(&device);
    if (status == cudaSuccess)
        status = cudaDeviceGetAttribute(&cap, cudaDevAttrMaxPersistingL2CacheSize, device);
    if (status == cudaSuccess)
        status = cudaDeviceGetAttribute(&max_window, cudaDevAttrMaxAccessPolicyWindowSize, device);
    if (status != cudaSuccess)
        return status;
    *reserved = std::min(requested, size_t(cap));
    *window = max_window;
    if (!*reserved)
        return cudaSuccess;
    size_t current = 0;
    if ((status = cudaDeviceGetLimit(&current, cudaLimitPersistingL2CacheSize)) != cudaSuccess)
        return status;
    if (current < *reserved &&
        (status = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, *reserved)) != cudaSuccess)
        return status;
    return cudaDeviceGetLimit(reserved, cudaLimitPersistingL2CacheSize);
}
extern "C" int ms_l2_mark(void *stream, void **node) {
    if (!node)
        return cudaErrorInvalidValue;
    cudaStreamCaptureStatus state;
    const cudaGraphNode_t *tail = nullptr;
    const cudaGraphEdgeData *edges = nullptr;
    size_t count = 0;
    auto err = cudaStreamGetCaptureInfo(static_cast<cudaStream_t>(stream), &state, nullptr, nullptr,
                                        &tail, &edges, &count);
    if (err != cudaSuccess)
        return err;
    if (state != cudaStreamCaptureStatusActive || count > 1)
        return cudaErrorInvalidValue;
    *node = count ? tail[0] : nullptr;
    return cudaSuccess;
}
extern "C" int ms_l2_set_nodes(void *stream, void *mark, void *base, size_t bytes, float ratio) {
    if (!base || !bytes || !(ratio > 0 && ratio <= 1))
        return cudaErrorInvalidValue;
    void *tail = nullptr;
    auto status = ms_l2_mark(stream, &tail);
    if (status)
        return status;
    auto node = static_cast<cudaGraphNode_t>(tail);
    cudaKernelNodeAttrValue attr{};
    attr.accessPolicyWindow = {base, bytes, ratio, cudaAccessPropertyPersisting,
                               cudaAccessPropertyStreaming};
    while (node != mark) {
        if (!node)
            return cudaErrorInvalidValue;
        cudaGraphNodeType type;
        if ((status = cudaGraphNodeGetType(node, &type)) != cudaSuccess)
            return status;
        if (type == cudaGraphNodeTypeKernel &&
            (status = cudaGraphKernelNodeSetAttribute(
                 node, cudaKernelNodeAttributeAccessPolicyWindow, &attr)) != cudaSuccess)
            return status;
        cudaGraphNode_t parents[2]{};
        cudaGraphEdgeData edges[2]{};
        size_t count = 2;
        if ((status = cudaGraphNodeGetDependencies(node, parents, edges, &count)) != cudaSuccess)
            return status;
        if (count > 1)
            return cudaErrorInvalidValue;
        node = count ? parents[0] : nullptr;
    }
    return cudaSuccess;
}

extern "C" int ms_capture_id(void *stream, uint64_t *id) {
    if (!id)
        return cudaErrorInvalidValue;
    cudaStreamCaptureStatus state;
    unsigned long long capture = 0;
    auto err = cudaStreamGetCaptureInfo(static_cast<cudaStream_t>(stream), &state, &capture);
    if (err != cudaSuccess)
        return err;
    if (state == cudaStreamCaptureStatusInvalidated)
        return cudaErrorStreamCaptureInvalidated;
    *id = state == cudaStreamCaptureStatusActive ? capture : 0;
    return cudaSuccess;
}
extern "C" int ms_graph_topology(void *raw, size_t *count, size_t *forks, size_t *joins) {
    if (!raw || !count || !forks || !joins)
        return cudaErrorInvalidValue;
    auto graph = static_cast<cudaGraph_t>(raw);
    auto err = cudaGraphGetNodes(graph, nullptr, count);
    if (err != cudaSuccess)
        return err;
    if (!*count)
        return cudaErrorInvalidValue;
    std::unique_ptr<cudaGraphNode_t[]> nodes(new (std::nothrow) cudaGraphNode_t[*count]);
    if (!nodes)
        return cudaErrorMemoryAllocation;
    if ((err = cudaGraphGetNodes(graph, nodes.get(), count)) != cudaSuccess)
        return err;
    size_t roots = 0, sinks = 0;
    *forks = *joins = 0;
    for (size_t i = 0; i < *count; ++i) {
        // PDL edges (including those emitted by cuBLAS) carry non-default
        // metadata. CUDA 13 reports cudaErrorLossyQuery when it is omitted.
        cudaGraphNode_t adjacent[2]{};
        cudaGraphEdgeData edges[2]{};
        size_t in = 2, out = 2;
        cudaGraphNodeType type;
        if ((err = cudaGraphNodeGetType(nodes[i], &type)) != cudaSuccess ||
            (err = cudaGraphNodeGetDependencies(nodes[i], adjacent, edges, &in)) != cudaSuccess ||
            (err = cudaGraphNodeGetDependentNodes(nodes[i], adjacent, edges, &out)) != cudaSuccess)
            return err;
        if (type == cudaGraphNodeTypeConditional ||
            type == cudaGraphNodeTypeGraph || type == cudaGraphNodeTypeHost)
            return cudaErrorInvalidValue;
        roots += in == 0;
        sinks += out == 0;
        *forks += out > 1;
        *joins += in > 1;
    }
    return roots == 1 && sinks == 1 ? cudaSuccess : cudaErrorInvalidValue;
}

extern "C" int ms_tail_rope_attention(const void *q, const void *k, const void *v,
                                      const void *cos, const void *sin, const int64_t *query_pos,
                                      void *out, int rows, int qh, int kh, int d,
                                      int qrs, int krs, int vrs, void *stream) {
    if (!q || !k || !v || !cos || !sin || !query_pos || !out || rows < 1 || qh < 1 || kh < 1 ||
        qh % kh != 0 || qh > 65535 || qrs < int64_t(qh) * d || krs < int64_t(kh) * d ||
        vrs < int64_t(kh) * d)
        return cudaErrorInvalidValue;
    auto s = static_cast<cudaStream_t>(stream);
    if (d == 128) {
        tail_rope_attention<128><<<qh, 128, 0, s>>>(
            (const bf16 *)q, (const bf16 *)k, (const bf16 *)v, (const bf16 *)cos, (const bf16 *)sin,
            query_pos, (bf16 *)out, rows, qh, kh, qrs, krs, vrs);
        return cudaGetLastError();
    }
    if (d == 64) {
        tail_rope_attention<64><<<qh, 128, 0, s>>>(
            (const bf16 *)q, (const bf16 *)k, (const bf16 *)v, (const bf16 *)cos, (const bf16 *)sin,
            query_pos, (bf16 *)out, rows, qh, kh, qrs, krs, vrs);
        return cudaGetLastError();
    }
    if (d == 256) {
        tail_rope_attention<256><<<qh, 128, 0, s>>>(
            (const bf16 *)q, (const bf16 *)k, (const bf16 *)v, (const bf16 *)cos, (const bf16 *)sin,
            query_pos, (bf16 *)out, rows, qh, kh, qrs, krs, vrs);
        return cudaGetLastError();
    }
    return cudaErrorInvalidValue;
}

extern "C" int ms_flat_graph_nodes(void *raw, size_t *count) {
    size_t forks, joins;
    auto status = ms_graph_topology(raw, count, &forks, &joins);
    if (status != cudaSuccess)
        return status;
    return forks || joins ? cudaErrorInvalidValue : cudaSuccess;
}
