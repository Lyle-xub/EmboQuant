#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace humming::progressive {
// A word holds 16 consecutive 2-bit weights from one row. Each byte
// supplies four K positions. The producer uses the matching K permutation
// on A, so the four selected byte lanes are already an IMMA B register.
template<int P> __device__ __forceinline__ void quad_prefix_words(
        const uint32_t (&p)[P], uint2 (&b)[2]) {
    uint32_t h = p[0];
    if constexpr(P == 1) {
        b[0] = make_uint2(h & 0x03030303, (h >> 2) & 0x03030303);
        b[1] = make_uint2((h >> 4) & 0x03030303, (h >> 6) & 0x03030303);
    } else {
        uint32_t l = p[1];
        uint32_t e = ((h<<2)&0xcccccccc) | (l&0x33333333);
        uint32_t o = (h&0xcccccccc) | ((l>>2)&0x33333333);
        if constexpr(P == 2) {
            b[0] = make_uint2(e&0x0f0f0f0f, o&0x0f0f0f0f);
            b[1] = make_uint2((e>>4)&0x0f0f0f0f, (o>>4)&0x0f0f0f0f);
        } else if constexpr(P == 3) {
            uint32_t d=p[2];
            b[0] = make_uint2(((e<<2)&0x3c3c3c3c)|(d&0x03030303),
                              ((o<<2)&0x3c3c3c3c)|((d>>2)&0x03030303));
            b[1] = make_uint2(((e>>2)&0x3c3c3c3c)|((d>>4)&0x03030303),
                              ((o>>2)&0x3c3c3c3c)|((d>>6)&0x03030303));
        } else {
            h=p[2]; l=p[3];
            uint32_t e1=((h<<2)&0xcccccccc)|(l&0x33333333);
            uint32_t o1=(h&0xcccccccc)|((l>>2)&0x33333333);
            b[0]=make_uint2(((e<<4)&0xf0f0f0f0)|(e1&0x0f0f0f0f),
                            ((o<<4)&0xf0f0f0f0)|(o1&0x0f0f0f0f));
            b[1]=make_uint2((e&0xf0f0f0f0)|((e1>>4)&0x0f0f0f0f),
                            (o&0xf0f0f0f0)|((o1>>4)&0x0f0f0f0f));
        }
    }
}
template<int P> __device__ __forceinline__ void quad_prefix(
        const uint32_t *p, size_t stride, uint2 (&b)[2]) {
    uint32_t words[P];
#pragma unroll
    for (int plane = 0; plane < P; ++plane) words[plane] = p[plane * stride];
    quad_prefix_words<P>(words, b);
}
}
