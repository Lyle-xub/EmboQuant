#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int threads = 128;

// Convert each legacy bitplane run in-place after encoding. Every thread reads
// its eight correction codes before any lane can change their original bytes.
__global__ void bank_repack_corrections(unsigned* residual, const int* offsets, int groups) {
    const int lane = threadIdx.x % 16;
    const int group = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    const unsigned live = __ballot_sync(0xffffffffu, group < groups);
    if (group >= groups) return;
    const int first = offsets[group];
    const int width = offsets[group + 1] - first;
    unsigned low = 0;
    uint64_t high = 0;
    #pragma unroll 1
    for (int bit = 0; bit < width; ++bit) {
        const uint4 src = reinterpret_cast<const uint4*>(residual)[first + bit];
        const int shift = 2 * lane;
        const unsigned p[4] = {src.x >> shift, src.y >> shift, src.z >> shift, src.w >> shift};
        unsigned bits = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) bits |= ((p[i] & 1u) | ((p[i] & 2u) << 3)) << i;
        if (width == 1) low = bits;
        else if (bit < 2) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) low |= ((bits >> i) & 1u) << (2 * i + bit);
        } else {
            high |= uint64_t(bits) << (8 * (bit - 2));
        }
    }
    __syncwarp(live);
    if (width == 0) return;
    auto* target = reinterpret_cast<uint8_t*>(residual + first * 4);
    if (width == 1) {
        target[lane] = static_cast<uint8_t>(low);
        return;
    }
    reinterpret_cast<uint16_t*>(target)[lane] = static_cast<uint16_t>(low);
    #pragma unroll 1
    for (int bit = 2; bit < width; ++bit)
        target[bit * 16 + lane] = static_cast<uint8_t>(high >> (8 * (bit - 2)));
}

__device__ __forceinline__ __nv_bfloat162 bfloat2(unsigned bits) {
    return __nv_bfloat162(__nv_bfloat162_raw{static_cast<unsigned short>(bits),
                                            static_cast<unsigned short>(bits >> 16)});
}

template<int Bits>
__device__ __forceinline__ unsigned to_fp8(unsigned a, unsigned b, __nv_bfloat162 scale,
                                          __nv_bfloat162 center, float gain_inv) {
    constexpr unsigned base = 0x4281u - (Bits / 2 - 1) * 0x100u;
    constexpr unsigned zero = Bits == 2 ? 0x4284u : Bits == 4 ? 0x4190u : 0x40c0u;
    const auto code = __hsub2(bfloat2(((a | (b << 16)) << 1) | (base * 0x10001u)),
                              bfloat2(zero * 0x10001u));
    const auto v = __hfma2(code, scale, center);
    const float2 f = __bfloat1622float2(v);
    return static_cast<unsigned>(__nv_cvt_float2_to_fp8x2(make_float2(f.x * gain_inv, f.y * gain_inv),
                                                          __NV_SATFINITE, __NV_E4M3));
}

template<int CodeBits>
__device__ __forceinline__ int predict(float fp8, float gain8, float inv, float origin) {
    float code = fmaf(fp8 * gain8, inv, origin);
    code *= float(1 << (CodeBits - 2));
    return __float2int_rd(fminf(float((1 << CodeBits) - 1), fmaxf(0.f, code)));
}

template<int Index, bool Wide>
__device__ __forceinline__ int correction(unsigned low, uint64_t high) {
    int adjust = (low >> (2 * Index)) & 3u;
    if constexpr (Wide) {
        #pragma unroll
        for (int i = 0; i < 5; ++i) adjust |= ((high >> (Index + 8 * i)) & 1u) << (2 + i);
    }
    return adjust;
}

template<int Index, int Bits, int CodeBits, bool Wide>
__device__ __forceinline__ unsigned decode_pair(unsigned bytes, unsigned low, uint64_t high, int minimum,
                                               float gain8, float inv, float origin,
                                               __nv_bfloat162 scale, __nv_bfloat162 center, float gain_inv) {
    const half2 half_pair(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(bytes), __NV_E4M3));
    const float2 pair = __half22float2(half_pair);
    const unsigned a = unsigned(predict<CodeBits>(pair.x, gain8, inv, origin) + minimum + correction<Index, Wide>(low, high))
                       >> (CodeBits - Bits);
    const unsigned b = unsigned(predict<CodeBits>(pair.y, gain8, inv, origin) + minimum + correction<Index + 1, Wide>(low, high))
                       >> (CodeBits - Bits);
    return to_fp8<Bits>(a, b, scale, center, gain_inv);
}

template<int Bits, int CodeBits, bool Cap>
__global__ void bank_decode_lane_corrections(const uint2* primary, const uint8_t* residual,
    const int* offsets, const int8_t* minima, const __nv_bfloat16* scale, const __nv_bfloat16* center,
    const float* gain8_ptr, const float* gain_ptr, uint2* output, int begin, int count) {
    const int lane = threadIdx.x % 16;
    const float gain = *gain8_ptr, gain_inv = 1.f / *gain_ptr;
    for (int pos = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
         pos < count; pos += gridDim.x * (blockDim.x / 16)) {
        const int group = begin + pos;
        const int first = offsets[group];
        const int width = offsets[group + 1] - first;
        const auto* corr = residual + first * 16;
        const uint2 bytes = primary[group * 16 + lane];
        unsigned low = 0;
        uint64_t high = 0;
        if (width == 1) {
            const unsigned mask = corr[lane];
            low = (mask | (mask << 4)) & 0x0f0fu;
            low = (low | (low << 2)) & 0x3333u;
            low = (low | (low << 1)) & 0x5555u;
        } else if (width >= 2) {
            low = reinterpret_cast<const uint16_t*>(corr)[lane];
            #pragma unroll 1
            for (int bit = 2; bit < width; ++bit)
                high |= uint64_t(corr[bit * 16 + lane]) << (8 * (bit - 2));
        }
        const auto s = scale[group], z = center[group];
        const float sc = __bfloat162float(s);
        const float inv = sc == 0.f ? 0.f : __frcp_rn(sc);
        const float origin = fmaf(-__bfloat162float(z), inv, 1.9921875f);
        const auto s2 = __bfloat162bfloat162(s), z2 = __bfloat162bfloat162(z);
        const int minimum = minima[group];
        #define PAIR(START, WORD, WIDE) decode_pair<START, Bits, CodeBits, WIDE>(WORD, low, high, minimum, gain, inv, origin, s2, z2, gain_inv)
        #define STORE(WIDE) output[pos * 16 + lane] = make_uint2( \
            PAIR(0, bytes.x, WIDE) | (PAIR(2, bytes.x >> 16, WIDE) << 16), \
            PAIR(4, bytes.y, WIDE) | (PAIR(6, bytes.y >> 16, WIDE) << 16))
        if (width <= 2) STORE(false);
        else STORE(true);
        #undef STORE
        #undef PAIR
        if constexpr (!Cap) break;
    }
}

template<int Bits, int CodeBits>
int launch_decode(const uint2* primary, const uint8_t* residual, const int* offsets, const int8_t* minima,
                  const __nv_bfloat16* scale, const __nv_bfloat16* center, const float* gain8,
                  const float* gain, uint2* output, int begin, int count, int cap, cudaStream_t stream) {
    constexpr int groups_per_cta = threads / 16;
    const int blocks = (count + groups_per_cta - 1) / groups_per_cta;
    if (cap > 0 && cap < blocks)
        bank_decode_lane_corrections<Bits, CodeBits, true><<<cap, threads, 0, stream>>>(
            primary, residual, offsets, minima, scale, center, gain8, gain, output, begin, count);
    else
        bank_decode_lane_corrections<Bits, CodeBits, false><<<blocks, threads, 0, stream>>>(
            primary, residual, offsets, minima, scale, center, gain8, gain, output, begin, count);
    return int(cudaPeekAtLastError());
}

}  // namespace

extern "C" int thor_bank_repack_corrections(unsigned* residual, const int* offsets, int groups, cudaStream_t stream) {
    if (groups <= 0 || !offsets) return int(cudaErrorInvalidValue);
    if (!residual) return int(cudaSuccess);
    const int grid = (groups + threads / 16 - 1) / (threads / 16);
    bank_repack_corrections<<<grid, threads, 0, stream>>>(residual, offsets, groups);
    return int(cudaPeekAtLastError());
}

extern "C" int thor_bank_fast_decode(const uint2* primary, const uint8_t* residual, const int* offsets,
    const int8_t* minima, const __nv_bfloat16* scale, const __nv_bfloat16* center, const float* gain8,
    const float* gain, uint2* output, int begin, int count, int code_bits, int bits, int cap, cudaStream_t stream) {
    if (!primary || !offsets || !minima || !scale || !center || !gain8 || !gain || !output || count <= 0 ||
        begin < 0 || cap < 0) return int(cudaErrorInvalidValue);
    if (!residual) residual = reinterpret_cast<const uint8_t*>(primary);
    #define CALL(B, C) return launch_decode<B, C>(primary, residual, offsets, minima, scale, center, gain8, gain, output, begin, count, cap, stream)
    if (bits == 2 && code_bits == 2) { CALL(2, 2); }
    if (bits == 2 && code_bits == 4) { CALL(2, 4); }
    if (bits == 2 && code_bits == 6) { CALL(2, 6); }
    if (bits == 4 && code_bits == 4) { CALL(4, 4); }
    if (bits == 4 && code_bits == 6) { CALL(4, 6); }
    if (bits == 6 && code_bits == 6) { CALL(6, 6); }
    #undef CALL
    return int(cudaErrorInvalidValue);
}
