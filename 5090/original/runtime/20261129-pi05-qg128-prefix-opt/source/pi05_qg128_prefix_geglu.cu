// FlashRT-style GeGLU consumer. Preserve BF16 rounding before native quantization.
#include "nvfp4_convert.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
using bf = __nv_bfloat16;
constexpr int chunk = 2048, threads = 256;

__device__ __forceinline__ float rounded_geglu(float g, float u) {
    const float gelu = g / (1.f + expf(-1.5957691216057308f * g * (1.f + .044715f * g * g)));
    return __bfloat162float(__float2bfloat16_rn(gelu * u));
}

template<bool FP8>
__global__ void qg128_prefix_geglu_packet(const bf* merged, uint8_t* packed, uint8_t* sf,
                                         const float* scale, int hidden) {
    const int row=blockIdx.x, col=blockIdx.y*chunk + threadIdx.x*8;
    const size_t output=size_t(row)*hidden + col;
    const bf* x=merged+size_t(row)*2*hidden+col;
    const uint4 g=*reinterpret_cast<const uint4*>(x);
    const uint4 u=*reinterpret_cast<const uint4*>(x+hidden);
    const auto* gv=reinterpret_cast<const __nv_bfloat162*>(&g);
    const auto* uv=reinterpret_cast<const __nv_bfloat162*>(&u);
    float v[8], peak=0.f;
    #pragma unroll
    for (int i=0;i<4;++i) {
        const float2 a=__bfloat1622float2(gv[i]), b=__bfloat1622float2(uv[i]);
        v[2*i]=rounded_geglu(a.x,b.x);
        v[2*i+1]=rounded_geglu(a.y,b.y);
        if constexpr (!FP8) peak=fmaxf(peak,fmaxf(fabsf(v[2*i]),fabsf(v[2*i+1])));
    }
    if constexpr (FP8) {
        const float inv=1.f / *scale;
        uint2 word;
        auto* dst=reinterpret_cast<uint16_t*>(&word);
        #pragma unroll
        for (int i=0;i<4;++i) {
            const float a=v[2*i]*inv,b=v[2*i+1]*inv;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(dst[i]) : "f"(a), "f"(b));
        }
        *reinterpret_cast<uint2*>(packed+output)=word;
    } else {
        peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,1));
        const uint8_t code=float_to_ue4m3_ceil(peak/6.f);
        const float local=ue4m3_to_float(code);
        const float inv=local>0.f ? 1.f/local : 0.f;
        uint32_t word=0;
        #pragma unroll
        for (int i=0;i<4;++i) {
            const uint8_t lo=float_to_fp4_e2m1_branchless(v[2*i]*inv);
            const uint8_t hi=float_to_fp4_e2m1_branchless(v[2*i+1]*inv);
            word |= uint32_t(lo | (hi<<4)) << (8*i);
        }
        *reinterpret_cast<uint32_t*>(packed+output/2)=word;
        if ((threadIdx.x & 1)==0) {
            const int group=col/16;
            const size_t index=(size_t(row/128)*(hidden/64)+group/4)*512+(row%32)*16+(row/32%4)*4+group%4;
            sf[index]=code;
        }
    }
}
}

extern "C" int pi05_prefix_geglu_pack(const bf* merged, uint8_t* packed, uint8_t* sf, const float* scale,
                                      int rows, int hidden, int fp8, cudaStream_t stream) {
    if (rows<=0 || hidden<=0 || hidden%chunk) return cudaErrorInvalidValue;
    const dim3 grid(rows,hidden/chunk);
    if (fp8) qg128_prefix_geglu_packet<true><<<grid,threads,0,stream>>>(merged,packed,sf,scale,hidden);
    else qg128_prefix_geglu_packet<false><<<grid,threads,0,stream>>>(merged,packed,sf,scale,hidden);
    return cudaGetLastError();
}
