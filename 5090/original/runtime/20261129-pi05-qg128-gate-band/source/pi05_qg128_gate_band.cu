// Same BF16-rounded GeGLU and E4M3 emission as the whole-prefix consumer.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
using bf = __nv_bfloat16;
constexpr int chunk=2048, threads=256;

__global__ void qg128_gate_band_geglu_a8(const bf* merged, uint8_t* result, const float* gain,
                                       int hidden, int stride,int start) {
    const int row=blockIdx.x, col=blockIdx.y*chunk+threadIdx.x*8;
    const bf* from=merged+size_t(row)*2*hidden+col;
    const uint4 g=*reinterpret_cast<const uint4*>(from), u=*reinterpret_cast<const uint4*>(from+hidden);
    const auto* gate=reinterpret_cast<const __nv_bfloat162*>(&g);
    const auto* up=reinterpret_cast<const __nv_bfloat162*>(&u);
    const float inv=1.f / *gain;
    uint2 bytes;
    uint16_t* dst=reinterpret_cast<uint16_t*>(&bytes);
    #pragma unroll
    for (int i=0;i<4;++i) {
        const float2 x=__bfloat1622float2(gate[i]), y=__bfloat1622float2(up[i]);
        const float p=x.x/(1.f+expf(-1.5957691216057308f*x.x*(1.f+.044715f*x.x*x.x)));
        const float q=x.y/(1.f+expf(-1.5957691216057308f*x.y*(1.f+.044715f*x.y*x.y)));
        const float lo=__bfloat162float(__float2bfloat16_rn(p*y.x))*inv;
        const float hi=__bfloat162float(__float2bfloat16_rn(q*y.y))*inv;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(dst[i]) : "f"(lo), "f"(hi));
    }
    *reinterpret_cast<uint2*>(result+size_t(row)*stride+start+col)=bytes;
}
}

extern "C" int pi05_gate_band_geglu_a8(const bf* merged,uint8_t* result,const float* gain,
                                      int rows,int hidden,int stride,int start,cudaStream_t stream) {
    if (rows<=0 || hidden<=0 || hidden%chunk || stride%8 || start<0 || start%8 || start+hidden>stride)
        return cudaErrorInvalidValue;
    qg128_gate_band_geglu_a8<<<dim3(rows,hidden/chunk),threads,0,stream>>>(merged,result,gain,hidden,stride,start);
    return cudaGetLastError();
}
