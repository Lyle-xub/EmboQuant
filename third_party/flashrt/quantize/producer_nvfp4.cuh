// SPDX-License-Identifier: Apache-2.0
// Adapted from FlashRT csrc/quantize/quantize_fp4_sfa_bf16.cu and
// gelu_mul_quant_nvfp4_swizzled.cu (f0653da8ed18505d2bd2177c78f9eac6cb6626ee).
#pragma once
#include <cuda_fp4.h>
#include <cuda_fp8.h>

namespace flash_rt::fp4 {

// A nibble indexes E2M1 values 0,.5,1,1.5,2,3,4,6. Look up
// twice the magnitudes as four byte lanes, then sign them in one INT8 dot.
__device__ __forceinline__ int twice_sum4(uint32_t nibbles) {
    const uint32_t values = __byte_perm(0x03020100u, 0x0c080604u, nibbles & 0x7777);
    const uint32_t signs = __byte_perm(0x01010101u, 0xffffffffu, (nibbles >> 1) & 0x4444);
    return __dp4a(int(values), int(signs), 0);
}

// A thread consumes one 16-element producer block out of shared memory.
// Subnormal scales, the all-zero block, and ties follow our producer ABI.
template<bool Sum = false>
__device__ __forceinline__ float pack_producer_block(
    const float *row, int cols, int r, int block, int kpad,
    uint8_t *packed, uint8_t *swizzled_scales) {
    float vals[16];
    float amax = 0.f;
    #pragma unroll
    for (int i=0;i<16;++i) {
        vals[i] = block*16+i < cols ? row[block*16+i] : 0.f;
        amax = fmaxf(amax,fabsf(vals[i]));
    }
    const __nv_fp8_e4m3 bs_q(amax > 0.f ? fmaxf(amax / 6.f, 0x1p-9f) : 0.f);
    const float inv_bs = amax > 0.f ? 1.f / static_cast<float>(bs_q) : 0.f;
    const size_t atom = size_t(r/128)*(kpad/64) + block/4;
    swizzled_scales[atom*512+(r%32)*16+(r%128/32)*4+block%4] = bs_q.__x;
    uint2 out;
    uint8_t *bytes = reinterpret_cast<uint8_t*>(&out);
    #pragma unroll
    for (int p=0;p<8;++p)
        bytes[p]=__nv_cvt_float2_to_fp4x2(make_float2(vals[2*p]*inv_bs,vals[2*p+1]*inv_bs),
                                           __NV_E2M1,cudaRoundNearest);
    reinterpret_cast<uint2*>(packed)[size_t(r)*(kpad/16)+block]=out;
    if constexpr (Sum) {
        const int twice = twice_sum4(out.x) + twice_sum4(out.x >> 16)
                        + twice_sum4(out.y) + twice_sum4(out.y >> 16);
        return float(twice) * (0.5f * float(bs_q));
    }
    return 0.f;
}
}
