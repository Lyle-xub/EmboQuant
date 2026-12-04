#pragma once

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace emboquant::centered {

// One global, weight-independent codebook for each prefix length. Store the
// W2 integers exactly. For wider prefixes map the negative endpoint to -6.
template <int P> constexpr int center = 1 << (2 * P - 1);
template <int P> constexpr float divisor = P == 1 ? 1.f : center<P> / 6.f;

template <int P> __host__ __device__ constexpr uint8_t code(int q) {
    constexpr float magnitudes[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    const int z = q - center<P>;
    float x = float(z < 0 ? -z : z) / divisor<P>;
    // E2M1 saturating round-to-nearest-even.
    unsigned index = 0;
    for (unsigned j = 0; j < 7; ++j) {
        float mid = 0.5f * (magnitudes[j] + magnitudes[j + 1]);
        if (x > mid || (x == mid && (j & 1)))
            ++index;
    }
    return uint8_t(index | (z < 0 ? 8 : 0));
}

template <int P> __host__ __device__ constexpr uint32_t packed_codes(int start) {
    return uint32_t(code<P>(start)) | (uint32_t(code<P>(start + 1)) << 8) |
           (uint32_t(code<P>(start + 2)) << 16) | (uint32_t(code<P>(start + 3)) << 24);
}

template <int P> struct Dictionary {
    uint32_t words[1 << (2 * P - 2)]{};
    constexpr Dictionary() {
        for (int i = 0; i < (1 << (2 * P - 2)); ++i)
            words[i] = packed_codes<P>(i * 4);
    }
};
template <int P> static __device__ __constant__ Dictionary<P> dictionary{};

// Each lane owns its own copy of each group of four adjacent entries:
// word[q/4][lane], byte[q%4]. All 32 byte loads are in distinct SMEM banks.
template <int P> __device__ __forceinline__ void fill(uint32_t *shared_lut) {
    if constexpr (P >= 3) {
        constexpr int entries = (1 << (2 * P - 2)) * 32;
        for (int i = threadIdx.x; i < entries; i += blockDim.x)
            shared_lut[i] = dictionary<P>.words[i / 32];
    }
}

__device__ __forceinline__ uint32_t permute4(uint32_t q) {
    constexpr uint32_t a = packed_codes<2>(0), b = packed_codes<2>(4);
    constexpr uint32_t c = packed_codes<2>(8), d = packed_codes<2>(12);
    uint32_t lo, hi;
    // The sign replication mode of generic PRMT yields zero for a nibble
    // whose top bit is set (all palette bytes have their sign bit clear).
    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(lo) : "r"(a), "r"(b), "r"(q));
    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(hi) : "r"(c), "r"(d), "r"(q ^ 0x8888));
    return lo | hi;
}

template <int P>
__device__ __forceinline__ uint2 decode16(const uint32_t *src, int stride, const uint32_t *shared_lut) {
    const uint32_t d0 = src[0];
    if constexpr (P == 1) {
        constexpr uint32_t lut = packed_codes<1>(0);
        const uint32_t even = d0 & 0x33333333, odd = (d0 >> 2) & 0x33333333;
        return make_uint2(__byte_perm(lut, lut, even) | (__byte_perm(lut, lut, odd) << 4),
                          __byte_perm(lut, lut, even >> 16) | (__byte_perm(lut, lut, odd >> 16) << 4));
    } else {
        const uint32_t d1 = src[stride];
        const uint32_t ev = ((d0 << 2) & 0xcccccccc) | (d1 & 0x33333333);
        const uint32_t od = (d0 & 0xcccccccc) | ((d1 >> 2) & 0x33333333);
        if constexpr (P == 2) {
            return make_uint2(permute4(ev) | (permute4(od) << 4),
                              permute4(ev >> 16) | (permute4(od >> 16) << 4));
        } else {
            const uint32_t d2 = src[2 * stride];
            uint32_t d3 = 0;
            if constexpr (P == 4)
                d3 = src[3 * stride];
            uint2 out = {};
            const int lane = threadIdx.x % 32;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                unsigned q = ((j % 2 ? od : ev) >> (4 * (j / 2))) & 15;
                q = (q << 2) | ((d2 >> (2 * j)) & 3);
                if constexpr (P == 4)
                    q = (q << 2) | ((d3 >> (2 * j)) & 3);
                unsigned v =
                    reinterpret_cast<const uint8_t *>(shared_lut)[(q >> 2) * 128 + lane * 4 + (q & 3)];
                if (j < 8)
                    out.x |= v << (4 * j);
                else
                    out.y |= v << (4 * (j - 8));
            }
            return out;
        }
    }
}

template <int P> __device__ __forceinline__ uint8_t sfw(float s) {
    float sf = s * (divisor<P> / float(1 << (2 * P - 2)));
    return __nv_fp8_e4m3(fmaxf(sf, 0x1p-9f)).__x;
}
template <int P> __device__ __forceinline__ float beta(float s, float neg_sz) {
    constexpr float ratio = (center<P> + 0.5f) / float(1 << (2 * P - 2));
    return fmaf(s, ratio, neg_sz);
}
} // namespace emboquant::centered
