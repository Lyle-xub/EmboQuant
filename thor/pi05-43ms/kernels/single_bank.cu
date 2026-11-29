#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr unsigned warp_mask = 0xffffffffu;
constexpr int group_size = 128;
constexpr int threads = 128;

// An FP8 byte predicts the truncated source code. The prediction is an encoding
// convenience only: a group-local signed residual corrects every prediction.
__device__ __forceinline__ int predict(unsigned byte, float w8_gain, float inverse_scale,
                                       float origin, int bits) {
    __nv_fp8_e4m3 fp8;
    fp8.__x = static_cast<unsigned char>(byte);
    float code = fmaf(float(fp8) * w8_gain, inverse_scale, origin);
    code *= float(1 << (bits - 2));
    return __float2int_rd(fminf(float((1 << bits) - 1), fmaxf(0.0f, code)));
}

__device__ __forceinline__ float inverse(float scale) {
    return scale == 0.0f ? 0.0f : __frcp_rn(scale);
}

__device__ __forceinline__ unsigned truncated(const unsigned* planes, int stride,
                                               int index, int position, int bits) {
    unsigned value = 0;
    int shift = position * 2;
    #pragma unroll
    for (int plane = 0; plane < 3; ++plane) {
        if (plane < bits / 2)
            value = (value << 2) | ((planes[plane * stride + index] >> shift) & 3u);
    }
    return value;
}

template<bool Write>
__global__ void encode_residual(const unsigned* planes, const unsigned* primary,
                               const __nv_bfloat16* scale, const __nv_bfloat16* center,
                               const float* gain, int groups, int bits,
                               uint8_t* widths, int8_t* minima, const int* offsets,
                               unsigned* residual) {
    int thread = blockIdx.x * blockDim.x + threadIdx.x;
    int group = thread / 32;
    int lane = thread % 32;
    if (group >= groups) return;
    int index = group * 8 + lane / 4;
    float inv = inverse(__bfloat162float(scale[group]));
    float origin = fmaf(-__bfloat162float(center[group]), inv, 1.9921875f);
    unsigned bytes = primary[thread];
    int diff[4];
    int lo = 63, hi = -63;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned code = truncated(planes, groups * 8, index, (lane % 4) * 4 + i, bits);
        diff[i] = int(code) - predict(bytes >> (i * 8), *gain, inv, origin, bits);
        lo = min(lo, diff[i]);
        hi = max(hi, diff[i]);
    }
    if constexpr (!Write) {
        lo = __reduce_min_sync(warp_mask, lo);
        hi = __reduce_max_sync(warp_mask, hi);
        if (lane == 0) {
            widths[group] = 32 - __clz(unsigned(hi - lo));
            minima[group] = int8_t(lo);
        }
    } else {
        lo = minima[group];
        int first = offsets[group];
        int width = offsets[group + 1] - first;
        for (int bit = 0; bit < width; ++bit) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                unsigned word = __ballot_sync(warp_mask, ((diff[i] - lo) >> bit) & 1);
                if (lane == i) residual[(first + bit) * 4 + i] = word;
            }
        }
    }
}

template<int Bits>
__device__ __forceinline__ unsigned to_fp8(unsigned q0, unsigned q1, __nv_bfloat162 s,
                                           __nv_bfloat162 z, float reciprocal_gain) {
    constexpr float step = 1.0f / (1 << (Bits - 2));
    const auto code = __floats2bfloat162_rn(float(q0) * step - (2.0f - 0.5f * step),
                                          float(q1) * step - (2.0f - 0.5f * step));
    const auto w = __hfma2(code, s, z);
    return unsigned(__nv_cvt_float2_to_fp8x2(make_float2(__bfloat162float(w.x) * reciprocal_gain,
                                                         __bfloat162float(w.y) * reciprocal_gain),
                                            __NV_SATFINITE, __NV_E4M3));
}

template<int Bits, bool Limited>
__global__ void decode_residual(const unsigned* primary, const unsigned* residual,
                               const int* offsets, const int8_t* minima,
                               const __nv_bfloat16* scale, const __nv_bfloat16* center,
                               const float* gain8, const float* gain, unsigned* output,
                               int begin_group, int group_count, int code_bits) {
    int lane = threadIdx.x % 32;
    float reciprocal_gain = 1.0f / *gain;
    for (int pos = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
         pos < group_count; pos += gridDim.x * (blockDim.x / 32)) {
        const int group = begin_group + pos;
        const int base = offsets[group];
        const int end = offsets[group + 1];
        const auto s = scale[group], z = center[group];
        const float inv = inverse(__bfloat162float(s));
        const float origin = fmaf(-__bfloat162float(z), inv, 1.9921875f);
        unsigned bytes = primary[group * 32 + lane];
        const int minimum = minima[group];
        unsigned correction[4] = {};
        for (int b = base; b < end; ++b) {
            const uint4 word = reinterpret_cast<const uint4*>(residual)[b];
            correction[0] |= ((word.x >> lane) & 1u) << (b - base);
            correction[1] |= ((word.y >> lane) & 1u) << (b - base);
            correction[2] |= ((word.z >> lane) & 1u) << (b - base);
            correction[3] |= ((word.w >> lane) & 1u) << (b - base);
        }
        unsigned q[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int val = predict(bytes >> (i * 8), *gain8, inv, origin, code_bits);
            q[i] = unsigned(val + minimum + int(correction[i])) >> (code_bits - Bits);
        }
        auto s2 = __bfloat162bfloat162(s), z2 = __bfloat162bfloat162(z);
        output[pos * 32 + lane] = to_fp8<Bits>(q[0], q[1], s2, z2, reciprocal_gain)
                                | (to_fp8<Bits>(q[2], q[3], s2, z2, reciprocal_gain) << 16);
        if constexpr (!Limited) break;
    }
}

template<int Bits>
int launch_decode(const unsigned* primary, const unsigned* residual, const int* offsets,
                  const int8_t* minima, const __nv_bfloat16* scale, const __nv_bfloat16* center,
                  const float* gain8, const float* gain, unsigned* output, int begin, int count,
                  int code_bits, int cap, cudaStream_t stream) {
    int blocks = (count + threads / 32 - 1) / (threads / 32);
    if (cap > 0 && cap < blocks)
        decode_residual<Bits, true><<<cap, threads, 0, stream>>>(
            primary, residual, offsets, minima, scale, center, gain8, gain, output, begin, count, code_bits);
    else
        decode_residual<Bits, false><<<blocks, threads, 0, stream>>>(
            primary, residual, offsets, minima, scale, center, gain8, gain, output, begin, count, code_bits);
    return int(cudaPeekAtLastError());
}
}  // namespace

extern "C" int thor_primary_residual_encode(const unsigned* planes, const unsigned* primary,
    const __nv_bfloat16* scale, const __nv_bfloat16* center, const float* gain8,
    int groups, int code_bits, uint8_t* widths, int8_t* minima, const int* offsets,
    unsigned* residual, cudaStream_t stream) {
    if (groups <= 0 || code_bits < 2 || code_bits > 6 || code_bits % 2)
        return int(cudaErrorInvalidValue);
    int blocks = (groups * 32 + threads - 1) / threads;
    if (offsets)
        encode_residual<true><<<blocks, threads, 0, stream>>>(
            planes, primary, scale, center, gain8, groups, code_bits, widths, minima, offsets, residual);
    else
        encode_residual<false><<<blocks, threads, 0, stream>>>(
            planes, primary, scale, center, gain8, groups, code_bits, widths, minima, nullptr, nullptr);
    return int(cudaPeekAtLastError());
}

extern "C" int thor_primary_residual_decode(const unsigned* primary, const unsigned* residual,
    const int* offsets, const int8_t* minima, const __nv_bfloat16* scale,
    const __nv_bfloat16* center, const float* gain8, const float* gain, unsigned* output,
    int begin, int count, int code_bits, int bits, int max_ctas, cudaStream_t stream) {
    if (count <= 0 || begin < 0 || bits > code_bits || code_bits > 6 || max_ctas < 0)
        return int(cudaErrorInvalidValue);
    #define CALL(B) return launch_decode<B>(primary, residual, offsets, minima, scale, center, \
                                            gain8, gain, output, begin, count, code_bits, max_ctas, stream)
    switch (bits) { case 2: CALL(2); case 4: CALL(4); case 6: CALL(6); }
    #undef CALL
    return int(cudaErrorInvalidValue);
}
