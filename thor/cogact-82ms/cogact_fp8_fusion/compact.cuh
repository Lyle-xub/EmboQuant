#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace live_e4m3 {
struct Maximum {
    __device__ float operator()(float a,float b) const { return fmaxf(a,b); }
};
template<bool Gate>
__device__ __forceinline__ unsigned encode_pair(unsigned raw,float scale,float inverse) {
    float2 v=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
    if constexpr(Gate) {
        // Original RTX high-width SwiGLU consumer divides each compact value.
        v.x/=scale; v.y/=scale;
    } else {
        v.x*=inverse; v.y*=inverse;
    }
    return __nv_cvt_float2_to_fp8x2(v,__NV_SATFINITE,__NV_E4M3);
}

template<int Parts,bool Gate>
__global__ void compact_to_fp8(const uint4* values,const float* peaks,uint2* packed,float* gain,int vectors) {
    __shared__ float scale,inv;
    if(threadIdx.x<32) {
        float p=0.f;
        for(int i=threadIdx.x;i<Parts;i+=32) p=fmaxf(p,peaks[i]);
        for(int offset=16;offset;offset/=2) p=fmaxf(p,__shfl_xor_sync(0xffffffffu,p,offset));
        if(!threadIdx.x) {
            const float g=Gate ? fmaxf(p,1.e-9f)/448.f : fmaxf(p/448.f,1.e-12f);
            scale=g;inv=1.f/g;
            if(!blockIdx.x) *gain=g;
        }
    }
    __syncthreads();
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<vectors;i+=blockDim.x*gridDim.x) {
        const uint4 p=values[i];
        packed[i]=make_uint2(encode_pair<Gate>(p.x,scale,inv)|(encode_pair<Gate>(p.y,scale,inv)<<16),
                             encode_pair<Gate>(p.z,scale,inv)|(encode_pair<Gate>(p.w,scale,inv)<<16));
    }
}
}
