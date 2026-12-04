#include "emboquant/runtime_api.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
using bf16 = __nv_bfloat16;

constexpr int kVisionRows = 2048;
constexpr int kVisionWidth = 768;
constexpr int kActionWidth = 720;
constexpr int kActionDim = 32;

constexpr int kPatchM = 32;
constexpr int kPatchN = 128;
constexpr int kPatchK = 64;
constexpr int kPatchThreads = 256;

constexpr int kImageSize = 256;
constexpr int kImageStride = kImageSize * kImageSize * 3;

__device__ __forceinline__ int bilinear_pixel(int top, int bottom, int wy) {
    // OpenCV's uint8 SIMD combine truncates both vertical products.
    return (((2048 - wy) * (top >> 4) >> 16) + (wy * (bottom >> 4) >> 16) + 2) >> 2;
}

__device__ __forceinline__ __nv_bfloat162 resize_pair(const uint8_t *raw, int sx, int y) {
    const int y0 = (y - 1) >> 1;
    const int wy = (y & 1) ? 512 : 1536;
    const int left = max(sx - 1, 0) * 3, right = min(sx + 1, kImageSize - 1) * 3, col = sx * 3;
    const auto *top = raw + max(y0, 0) * kImageSize * 3;
    const auto *bottom = raw + min(y0 + 1, kImageSize - 1) * kImageSize * 3;
    const int center_top = top[col] * 1536, center_bottom = bottom[col] * 1536;
    const int even = bilinear_pixel(center_top + top[left] * 512, center_bottom + bottom[left] * 512, wy);
    const int odd = bilinear_pixel(center_top + top[right] * 512, center_bottom + bottom[right] * 512, wy);
    // Multiplying by the FP32 reciprocal gives the same BF16 rounding as
    // resize_norm's round-to-nearest divide for each of the 256 uint8 inputs.
    constexpr float scale = 1.f / 127.5f;
    return __floats2bfloat162_rn((float(even) - 127.5f) * scale, (float(odd) - 127.5f) * scale);
}

__device__ __forceinline__ __nv_bfloat162 patch_pair(const uint8_t *raw, int row, int k) {
    const int sx = (row % 32) * 8 + (k % 16) / 2;
    const int y = ((row / 32) % 32) * 16 + (k / 16) % 16;
    return resize_pair(raw + (row / 1024) * kImageStride + k / 256, sx, y);
}

__global__ void resize_channels_last(const uint8_t *__restrict__ raw, __nv_bfloat162 *__restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int sx = i % kImageSize, y = (i / kImageSize) % (2 * kImageSize);
    raw += (i / (2 * kImageSize * kImageSize)) * kImageStride;
    const auto red = resize_pair(raw, sx, y);
    const auto green = resize_pair(raw + 1, sx, y);
    const auto blue = resize_pair(raw + 2, sx, y);
    out[3 * i] = __lows2bfloat162(red, green);
    out[3 * i + 1] = __halves2bfloat162(__low2bfloat16(blue), __high2bfloat16(red));
    out[3 * i + 2] = __highs2bfloat162(green, blue);
}

__device__ __forceinline__ int patch_vector(int row, int vector) {
    return row * (kPatchK / 8) + (vector ^ (row % 8));
}

__device__ __forceinline__ void patch_stage_weights(uint4 *b, const bf16 *weight) {
    constexpr int vectors = kPatchK / 8;
    #pragma unroll
    for (int i = threadIdx.x; i < kPatchN * vectors; i += kPatchThreads) {
        const int col = i / vectors, vector = i % vectors;
        const auto address = static_cast<unsigned>(__cvta_generic_to_shared(b + patch_vector(col, vector)));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::
                     "r"(address), "l"(weight + col * kVisionWidth + vector * 8) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__global__ void patch_embed(const uint8_t *__restrict__ raw, const bf16 *__restrict__ weight,
                            const bf16 *__restrict__ bias, const bf16 *__restrict__ position,
                            bf16 *__restrict__ out) {
    constexpr int columns = 32;
    constexpr int per_warp = columns / 8;
    constexpr int vectors = kPatchK / 8;
    __shared__ uint4 a[kPatchM * vectors], b[2][kPatchN * vectors];
    const int row = blockIdx.x * kPatchM, col = blockIdx.y * kPatchN;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int warp_row = (warp / 4) * 16, warp_col = (warp % 4) * columns;

    float acc[per_warp][4]{};
    patch_stage_weights(b[0], weight + col * kVisionWidth);
    for (int base = 0; base < kVisionWidth; base += kPatchK) {
        const int stage = (base / kPatchK) % 2;
        #pragma unroll
        for (int i = threadIdx.x; i < kPatchM * (kPatchK / 2); i += kPatchThreads) {
            const int r = i / (kPatchK / 2), k = 2 * (i % (kPatchK / 2));
            reinterpret_cast<__nv_bfloat162 *>(a + patch_vector(r, k / 8))[k % 8 / 2] =
                patch_pair(raw, row + r, base + k);
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (base + kPatchK < kVisionWidth)
            patch_stage_weights(b[1 - stage], weight + col * kVisionWidth + base + kPatchK);
        #pragma unroll
        for (int k = 0; k < kPatchK; k += 16) {
            const auto a_addr = static_cast<unsigned>(__cvta_generic_to_shared(
                a + patch_vector(warp_row + lane % 16, k / 8 + lane / 16)));
            unsigned fa[4];
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];"
                         : "=r"(fa[0]), "=r"(fa[1]), "=r"(fa[2]), "=r"(fa[3]) : "r"(a_addr));
            #pragma unroll
            for (int j = 0; j < per_warp; ++j) {
                const auto b_addr = static_cast<unsigned>(__cvta_generic_to_shared(
                    b[stage] + patch_vector(warp_col + j * 8 + lane % 8, k / 8 + lane / 8 % 2)));
                unsigned fb[2];
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];"
                             : "=r"(fb[0]), "=r"(fb[1]) : "r"(b_addr));
                auto &c = acc[j];
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                             "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                             : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                             : "r"(fa[0]), "r"(fa[1]), "r"(fa[2]), "r"(fa[3]), "r"(fb[0]), "r"(fb[1]));
            }
        }
        __syncthreads();
    }
    auto store = [&](int row_offset, int c, float x, float y) {
        const int r = row + warp_row + lane / 4 + row_offset;
        const auto b = *reinterpret_cast<const __nv_bfloat162 *>(bias + c);
        const auto p = *reinterpret_cast<const __nv_bfloat162 *>(position + (r % 1024) * kVisionWidth + c);
        // Conv2d rounds its output before adding BF16 bias. Position addition
        // is a second BF16 epilogue in SigLIP.
        const auto conv = __hadd2(__floats2bfloat162_rn(x, y), b);
        *reinterpret_cast<__nv_bfloat162 *>(out + r * kVisionWidth + c) = __hadd2(conv, p);
    };
    #pragma unroll
    for (int j = 0; j < per_warp; ++j) {
        const int c = col + warp_col + 8 * j + 2 * (lane % 4);
        store(0, c, acc[j][0], acc[j][1]);
        store(8, c, acc[j][2], acc[j][3]);
    }
}

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int i = 16; i > 0; i >>= 1)
        x += __shfl_down_sync(0xffffffff, x, i);
    return x;
}

__global__ void normalize_shuffle(const bf16 *__restrict__ x, const bf16 *__restrict__ weight,
                                   const bf16 *__restrict__ bias, bf16 *__restrict__ out) {
    const int r = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    x += r * kVisionWidth;
    float v[kVisionWidth / 32], sum = 0.f;
    #pragma unroll
    for (int i = 0; i < kVisionWidth / 32; ++i) {
        v[i] = float(x[i * 32 + lane]);
        sum += v[i];
    }
    const float mean = __shfl_sync(0xffffffff, warp_sum(sum), 0) / kVisionWidth;
    float var = 0.f;
    #pragma unroll
    for (int i = 0; i < kVisionWidth / 32; ++i) {
        v[i] -= mean;
        var = fmaf(v[i], v[i], var);
    }
    const float inv = rsqrtf(__shfl_sync(0xffffffff, warp_sum(var), 0) / kVisionWidth + 1e-6f);
    const int y = (r / 32) % 32, col = r % 32;
    const int tile = (r / 1024) * 64 + (y / 4) * 8 + col / 4;
    const int patch = (y % 4) * 4 + col % 4;
    out += (tile * 16 + patch) * kVisionWidth;
    #pragma unroll
    for (int i = 0; i < kVisionWidth / 32; ++i) {
        const int c = i * 32 + lane;
        out[c] = __float2bfloat16_rn(fmaf(v[i] * inv, float(weight[c]), float(bias[c])));
    }
}

__global__ void action_euler(const bf16 *__restrict__ x, const bf16 *__restrict__ norm,
                             const float *__restrict__ weight, const float *__restrict__ bias,
                             const float *sample, float *out) {
    constexpr int warps = 8;
    __shared__ float normalized[kActionWidth], reduction[warps];
    const int row = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    x += row * kActionWidth;
    float squares = 0.f;
    for (int i = threadIdx.x; i < kActionWidth; i += blockDim.x) {
        const float v = float(x[i]);
        squares = fmaf(v, v, squares);
    }
    squares = warp_sum(squares);
    if (lane == 0) reduction[warp] = squares;
    __syncthreads();
    float total = 0.f;
    #pragma unroll
    for (int i = 0; i < warps; ++i) total += reduction[i];
    const float inv = rsqrtf(total / kActionWidth + 1e-5f);
    for (int i = threadIdx.x; i < kActionWidth; i += blockDim.x)
        normalized[i] = float(__hmul(__float2bfloat16_rn(float(x[i]) * inv), norm[i]));
    __syncthreads();
    for (int c = warp; c < kActionDim; c += warps) {
        float velocity = 0.f;
        for (int i = lane; i < kActionWidth; i += 32)
            velocity = fmaf(normalized[i], weight[c * kActionWidth + i], velocity);
        velocity = warp_sum(velocity);
        if (lane == 0) {
            const int index = row * kActionDim + c;
            out[index] = __fadd_rn(sample[index], __fmul_rn(-0.1f, velocity + bias[c]));
        }
    }
}

__global__ void action_embed(const float *__restrict__ sample, const float *__restrict__ weight,
                              const float *__restrict__ bias, const bf16 *__restrict__ time,
                              bf16 *__restrict__ out) {
    constexpr int channels = 64;
    __shared__ float input[kActionDim];
    const int row = blockIdx.x;
    const int c = blockIdx.y * channels + threadIdx.x / 4;
    const int lane = threadIdx.x % 4;
    if (threadIdx.x < kActionDim) input[threadIdx.x] = sample[row * kActionDim + threadIdx.x];
    __syncthreads();
    if (c >= kActionWidth) return;
    const auto *w = reinterpret_cast<const float4 *>(weight + c * kActionDim);
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float4 v = w[lane + j * 4];
        const int i = lane * 4 + j * 16;
        sum = fmaf(v.x, input[i], sum);
        sum = fmaf(v.y, input[i + 1], sum);
        sum = fmaf(v.z, input[i + 2], sum);
        sum = fmaf(v.w, input[i + 3], sum);
    }
    // The final channel tile has 16 outputs, an integer number of warps.
    sum += __shfl_xor_sync(0xffffffff, sum, 2);
    sum += __shfl_xor_sync(0xffffffff, sum, 1);
    if (lane == 0) {
        out[row * 2 * kActionWidth + c] = __float2bfloat16_rn(sum + bias[c]);
        out[row * 2 * kActionWidth + kActionWidth + c] = time[c];
    }
}
}  // namespace

extern "C" int ms_smolvla_patch(const void *pixels, const void *weight, const void *bias,
                                 const void *position, void *out, void *stream) {
    if (!pixels || !weight || !bias || !position || !out) return cudaErrorInvalidValue;
    patch_embed<<<dim3(kVisionRows / kPatchM, kVisionWidth / kPatchN), kPatchThreads, 0,
                  static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t *>(pixels), static_cast<const bf16 *>(weight),
        static_cast<const bf16 *>(bias), static_cast<const bf16 *>(position), static_cast<bf16 *>(out));
    return cudaGetLastError();
}

extern "C" int ms_smolvla_resize_channels_last(const void *pixels, void *out, void *stream) {
    if (!pixels || !out) return cudaErrorInvalidValue;
    constexpr int pairs = 4 * kImageSize * kImageSize;
    resize_channels_last<<<pairs / kPatchThreads, kPatchThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t *>(pixels), static_cast<__nv_bfloat162 *>(out));
    return cudaGetLastError();
}

extern "C" int ms_smolvla_vision_shuffle(const void *x, const void *weight, const void *bias,
                                          void *out, void *stream) {
    if (!x || !weight || !bias || !out || x == out) return cudaErrorInvalidValue;
    normalize_shuffle<<<kVisionRows / 4, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16 *>(x), static_cast<const bf16 *>(weight),
        static_cast<const bf16 *>(bias), static_cast<bf16 *>(out));
    return cudaGetLastError();
}

extern "C" int ms_smolvla_action_euler(const void *x, const void *norm, const void *weight,
                                       const void *bias, const void *sample, void *out, void *stream) {
    if (!x || !norm || !weight || !bias || !sample || !out) return cudaErrorInvalidValue;
    action_euler<<<50, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16 *>(x), static_cast<const bf16 *>(norm), static_cast<const float *>(weight),
        static_cast<const float *>(bias), static_cast<const float *>(sample), static_cast<float *>(out));
    return cudaGetLastError();
}

extern "C" int ms_smolvla_action_embed(const void *sample, const void *weight, const void *bias,
                                       const void *time, void *out, void *stream) {
    if (!sample || !weight || !bias || !time || !out) return cudaErrorInvalidValue;
    action_embed<<<dim3(50, (kActionWidth + 63) / 64), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float *>(sample), static_cast<const float *>(weight),
        static_cast<const float *>(bias), static_cast<const bf16 *>(time), static_cast<bf16 *>(out));
    return cudaGetLastError();
}
