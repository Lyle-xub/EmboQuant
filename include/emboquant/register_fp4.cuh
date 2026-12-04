#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <utility>

namespace emboquant::register_fp4 {

// In units of s0 the signed code is (q+.5)/4^(P-1) - 2. At W2/W4
// it is an exact sum of one or two E2M1 digits with scales s0 and s0/4.
// For W6/W8 use the closest pair with scales s0/2 and s0/16. The exact
// affine offset 2*s0+neg is common to all routes.
constexpr int twice_e2m1(int code) {
    constexpr int mag[]{0, 1, 2, 3, 4, 6, 8, 12};
    return (code & 8 ? -1 : 1) * mag[code & 7];
}

template <int P> constexpr uint8_t closest_pair(int q) {
    constexpr int d = 1 << (2 * P - 2);
    const int target = 16 * (2 * q + 1 - 4 * d);
    int best_error = 1 << 30, best = 0;
    for (int hi = 0; hi < 16; ++hi) {
        for (int lo = 0; lo < 16; ++lo) {
            int delta = (8 * twice_e2m1(hi) + twice_e2m1(lo)) * d - target;
            int error = delta < 0 ? -delta : delta;
            if (error < best_error) {
                best_error = error;
                best = hi | (lo << 4);
            }
        }
    }
    return uint8_t(best);
}

template <int P> constexpr uint32_t dictionary_word(int index) {
    return uint32_t(closest_pair<P>(4 * index)) | (uint32_t(closest_pair<P>(4 * index + 1)) << 8) |
           (uint32_t(closest_pair<P>(4 * index + 2)) << 16) |
           (uint32_t(closest_pair<P>(4 * index + 3)) << 24);
}
template <int P, int... I>
static __device__ const uint32_t codebook[sizeof...(I)] = {dictionary_word<P>(I)...};

struct Dictionary {
    uint32_t first, second;
};
template <int P, int... I>
__device__ __forceinline__ Dictionary load_dictionary(std::integer_sequence<int, I...>) {
    int lane = threadIdx.x & 31;
    if constexpr (P == 3)
        return {codebook<P, I...>[lane & 15], 0};
    else if constexpr (P == 4)
        return {codebook<P, I...>[lane], codebook<P, I...>[lane + 32]};
    else
        return {};
}

__device__ __forceinline__ uint2 digit16(uint32_t d) {
    // PRMT maps each 2-bit digit to the byte containing E2M1(d - 1.5).
    constexpr unsigned lut = 0x0301090b;
    unsigned ev = d & 0x33333333, od = (d >> 2) & 0x33333333;
    return make_uint2(__byte_perm(lut, lut, ev) | (__byte_perm(lut, lut, od) << 4),
                      __byte_perm(lut, lut, ev >> 16) | (__byte_perm(lut, lut, od >> 16) << 4));
}

struct Terms {
    uint2 hi, lo;
};
// Each table contains the four output nibble codes for a plane digit.
// The odd table puts those codes directly in the upper half of each byte.
template <uint32_t EvenTable, uint32_t OddTable>
__device__ __forceinline__ uint2 map_plane_digits(uint32_t plane) {
    const uint32_t even = plane & 0x33333333u, odd = (plane >> 2) & 0x33333333u;
    return make_uint2(__byte_perm(EvenTable, EvenTable, even) | __byte_perm(OddTable, OddTable, odd),
                      __byte_perm(EvenTable, EvenTable, even >> 16) | __byte_perm(OddTable, OddTable, odd >> 16));
}

__device__ __forceinline__ Terms independent_w4_terms(const uint32_t (&planes)[2]) {
    // At scales s/2 and s/4 the signed E0M3 terms 2*(d0-2) and d1
    // reconstruct s*(d0+d1/4-2). The correction adds 2.125*s + neg.
    return {map_plane_digits<0x02000a0cu, 0x2000a0c0u>(planes[0]),
            map_plane_digits<0x03020100u, 0x30201000u>(planes[1])};
}

// Four-bit E0M3 is a sign and a three-bit integer magnitude on SM110a.
// The high term represents the top three prefix bits shifted into [-4,3].
// The low term is exact at W4/W6. At W8 it rounds the remaining five bits
// to the nearest signed magnitude. No per-element FP32 conversion is needed.
struct Nibbles {
    uint32_t even, odd;
};
__device__ __forceinline__ uint2 lookup8(Nibbles a, uint32_t lo, uint32_t hi) {
    return make_uint2(__byte_perm(lo, hi, a.even) | (__byte_perm(lo, hi, a.odd) << 4),
                      __byte_perm(lo, hi, a.even >> 16) | (__byte_perm(lo, hi, a.odd >> 16) << 4));
}
constexpr float w8_low_scale = 1.f / 32.f;

template <int P> __device__ __forceinline__ Terms integer_pair(const uint32_t (&b)[P]) {
    if constexpr (P == 1)
        return {digit16(b[0]), {}};
    else {
        const uint32_t high_even = ((b[0] & 0x33333333u) << 1) | ((b[1] >> 1) & 0x11111111u);
        const uint32_t high_odd = ((b[0] >> 1) & 0x66666666u) | ((b[1] >> 3) & 0x11111111u);
        auto hi = lookup8({high_even, high_odd}, 0x090a0b0c, 0x03020100);
        if constexpr (P == 2) {
            // Each selector contains the residual bit of two adjacent weights.
            const uint32_t sel = b[1] & 0x55555555u;
            return {hi, make_uint2(__byte_perm(0x00000100, 0x00001110, sel),
                                   __byte_perm(0x00000100, 0x00001110, sel >> 16))};
        } else if constexpr (P == 3) {
            // Build two unsigned three-bit residuals per output byte.
            const uint32_t a = b[2] & 0x77777777u;
            const uint32_t c = (b[1] & 0x55555555u) | ((b[2] >> 2) & 0x22222222u);
            auto pair = [](uint32_t a, uint32_t c) {
                return __byte_perm(0x03020100, 0x13121110, a) |
                       __byte_perm(0x24200400, 0x64604440, c);
            };
            return {hi, make_uint2(pair(a, c), pair(a >> 16, c >> 16))};
        } else {
            // Work on sixteen independent 2-bit fields. If the fine digit
            // rounds a coarse value of three upward, saturate to magnitude 7.
            constexpr uint32_t mask = 0x55555555u;
            const uint32_t negative = ~b[1] & mask;
            const uint32_t coarse = b[2] ^ (negative * 3);
            const uint32_t parity = (b[3] ^ (b[3] >> 1)) & mask;
            const uint32_t carry = (b[3] ^ negative) & (mask ^ parity);
            const uint32_t overflow = carry & coarse & (coarse >> 1);
            const uint32_t rounded = coarse + (carry ^ overflow);
            const uint32_t a = rounded & 0x77777777u;
            const uint32_t c = parity | overflow | ((rounded >> 2) & 0x22222222u);
            auto pair = [](uint32_t a, uint32_t c, uint32_t sign) {
                return __byte_perm(0x06040200, 0x26242220, a) |
                       __byte_perm(0x41400100, 0x51501110, c) |
                       __byte_perm(0x08000800, 0x88808880, sign);
            };
            return {hi, make_uint2(pair(a, c, negative), pair(a >> 16, c >> 16, negative >> 16))};
        }
    }
}

// Each input bit occupies the low position of sixteen independent 2-bit fields.
__device__ __forceinline__ uint2 pack_fields(uint32_t bit0, uint32_t bit1,
                                            uint32_t bit2, uint32_t sign) {
    const uint32_t low = bit0 | (bit1 << 1), high = bit2 | (sign << 1);
    auto zip = [](uint32_t x) {
        uint32_t t = (x ^ (x >> 4)) & 0x00f000f0;
        x ^= t ^ (t << 4);
        t = (x ^ (x >> 2)) & 0x0c0c0c0c;
        return x ^ t ^ (t << 2);
    };
    return make_uint2(zip(__byte_perm(low, high, 0x5140)), zip(__byte_perm(low, high, 0x7362)));
}

// Round the centered prefix in parallel to an E2M1 high term and round its
// remainder at one eighth of the high scale. The positive high anchors span
// 0..1 in quarters of s0, then 1..2 in halves. Each branch below is over
// packed bits, with the same instruction stream for all sixteen elements.
template<int P>
__device__ __forceinline__ Terms parallel_pair(const uint32_t (&digit)[P]) {
    constexpr uint32_t mask = 0x55555555u;
    const uint32_t sign = ~(digit[0] >> 1) & mask;
    const uint32_t outer = (digit[0] & mask) ^ sign;   // magnitude >= s0
    const uint32_t half = ((digit[1] >> 1) & mask) ^ sign;
    const uint32_t quarter = (digit[1] & mask) ^ sign;
    const uint32_t eighth = ((digit[2] >> 1) & mask) ^ sign;
    const uint32_t sixteenth = (digit[2] & mask) ^ sign;

    const uint32_t round_up = (outer & quarter) | (~outer & eighth);
    const uint32_t high0 = ((outer & half) | (~outer & quarter)) ^ round_up;
    const uint32_t high1 = (outer & half & quarter) | (~outer & (half ^ (quarter & eighth)));
    const uint32_t high2 = outer | (half & quarter & eighth);
    const uint32_t top = outer & (eighth ^ round_up);
    const uint32_t next = sixteenth ^ round_up;
    uint32_t low0, low1, low2;
    if constexpr (P == 3) {
        // Four centered residual bins map to E2M1 magnitudes 1,3,4,5.
        low0 = (~top & mask) | next;
        low1 = ~top & next;
        low2 = top;
    } else {
        const uint32_t u = ((digit[3] >> 1) & mask) ^ sign ^ round_up;
        const uint32_t v = (digit[3] & mask) ^ sign ^ round_up;
        // |residual|/s0 = (bin + 0.5)/64, where bin encodes top,next,u,v.
        const uint32_t mid = u ^ v;
        low0 = (~top & mid) | (top & (next ^ u));
        low1 = (~top & ((next & ~(u & v)) | (~next & u & v))) | (top & next & u);
        low2 = top | (next & u & v);
    }
    return {pack_fields(high0, high1, high2, sign),
            pack_fields(low0, low1, low2, sign ^ round_up)};
}

template <int P, bool Parallel>
__device__ __forceinline__ Terms transcode(const uint32_t (&digit)[P], Dictionary dict) {
    if constexpr (P == 1)
        return {digit16(digit[0]), {}};
    else if constexpr (P == 2)
        return {digit16(digit[0]), digit16(digit[1])};
    else if constexpr (Parallel)
        return parallel_pair<P>(digit);
    else {
        Terms result{};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            unsigned q = 0;
#pragma unroll
            for (int p = 0; p < P; ++p)
                q = (q << 2) | ((digit[p] >> (2 * j)) & 3);
            uint32_t word = __shfl_sync(0xffffffff, dict.first, (q >> 2) & 31);
            if constexpr (P == 4) {
                uint32_t upper = __shfl_sync(0xffffffff, dict.second, (q >> 2) & 31);
                if (q & 128)
                    word = upper;
            }
            unsigned pair = (word >> ((q & 3) * 8)) & 255;
            if (j < 8) {
                result.hi.x |= (pair & 15u) << (j * 4);
                result.lo.x |= (pair >> 4) << (j * 4);
            } else {
                result.hi.y |= (pair & 15u) << ((j - 8) * 4);
                result.lo.y |= (pair >> 4) << ((j - 8) * 4);
            }
        }
        return result;
    }
}

// A warp owns a whole 8N x 128K tile. Each lane loads adjacent rows of
// the same 16 weights. Exchange one word so each lane owns 32 consecutive
// weights of one row before the two 16-byte operand stores.
struct PackedTerms { uint4 hi, lo; };

template <int P, bool Parallel, bool Atom32, bool Integer, bool IndependentW4 = false>
__device__ __forceinline__ PackedTerms pack_terms(const uint32_t (&own)[P], const uint32_t (&other)[P],
                                                  Dictionary dict) {
    const int side = (threadIdx.x >> 2) & 1;
    auto convert = [&](const uint32_t (&digits)[P]) {
        if constexpr (IndependentW4) {
            static_assert(P == 2 && Integer);
            return independent_w4_terms(digits);
        } else if constexpr (Integer)
            return integer_pair<P>(digits);
        else
            return transcode<P, Parallel>(digits, dict);
    };
    const Terms a = convert(own), b = convert(other);
    const auto concatenate = [side](uint2 a, uint2 b) {
        if constexpr (!Atom32)
            if (side)
                return make_uint4(b.x, b.y, a.x, a.y);
        return make_uint4(a.x, a.y, b.x, b.y);
    };
    if constexpr (P == 1)
        return {concatenate(a.hi, b.hi), {}};
    else
        return {concatenate(a.hi, b.hi), concatenate(a.lo, b.lo)};
}

template <int P, bool Parallel, bool Staged, bool Atom32, bool Integer, bool IndependentW4 = false>
__device__ __forceinline__ PackedTerms unpack_values(const uint32_t *base, size_t stride, bool valid,
                                                     Dictionary dict, int raw_group) {
    const int lane = threadIdx.x & 31, side = (lane >> 2) & 1;
    uint32_t own[P], other[P];
#pragma unroll
    for (int p = 0; p < P; ++p) {
        if constexpr (Atom32) {
            // A 128B TMA sector contains sixteen K words for each of two
            // sets of eight rows. Its 32B swizzle moves the second sector
            // by eight banks, giving each lane a unique bank for both LDS.
            const int row = (lane & 3) * 2 + side;
            const int word = (lane >> 3) * 16 + row;
            const int sector = raw_group * 2 + (lane >> 4);
            const int index = word ^ ((sector & 3) * 8);
            own[p] = base[p * stride + index];
            other[p] = base[p * stride + (index ^ 8)];
        } else {
            uint2 v{};
            if constexpr (Staged) {
                // Both halves of the warp consume a contiguous 128B sector.
                const auto addr = __cvta_generic_to_shared(base + p * stride + lane * 2);
                asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];"
                             : "=r"(v.x), "=r"(v.y) : "r"(uint32_t(addr)) : "memory");
            } else if (valid) {
                asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];"
                             : "=r"(v.x), "=r"(v.y) : "l"(base + p * stride + lane * 2));
            }
            own[p] = side ? v.y : v.x;
            other[p] = __shfl_xor_sync(0xffffffff, side ? v.x : v.y, 4);
        }
    }
    return pack_terms<P, Parallel, Atom32, Integer, IndependentW4>(own, other, dict);
}

template <int P, class Stage>
__device__ __forceinline__ void store_packed(Stage &st, int tile, PackedTerms values) {
    const int lane = threadIdx.x & 31;
    const int row = tile * 8 + (lane & 3) * 2 + ((lane >> 2) & 1);
    const int byte = ((lane >> 3) * 16) ^ ((row & 6) << 3);
    *reinterpret_cast<uint4 *>(st.w[0][row] + byte) = values.hi;
    if constexpr (P > 1)
        *reinterpret_cast<uint4 *>(st.w[1][row] + byte) = values.lo;
}

template <int P, bool Parallel, bool Staged = false, bool Atom32 = false, bool Integer = false,
          bool IndependentW4 = false, class Stage>
__device__ __forceinline__ void unpack(Stage &st, const uint32_t *base, size_t stride, bool valid,
                                       int tile, Dictionary dict, int raw_group = 0) {
    auto values = unpack_values<P, Parallel, Staged, Atom32, Integer, IndependentW4>(base, stride, valid, dict, raw_group);
    store_packed<P>(st, tile, values);
}

// Complete the peer CTA's decoded-operand transaction on arrival of the 16B store.
__device__ __forceinline__ void store_peer(uint4 *dst, uint4 v, int peer, uint64_t *barrier) {
    asm volatile("{ .reg .b32 d, m; mapa.shared::cluster.u32 d, %0, %2; "
                 "mapa.shared::cluster.u32 m, %1, %2; "
                 "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [d], {%3,%4,%5,%6}, [m]; }"
                 :: "r"(uint32_t(__cvta_generic_to_shared(dst))), "r"(uint32_t(__cvta_generic_to_shared(barrier))),
                    "r"(peer), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
} // namespace emboquant::register_fp4
