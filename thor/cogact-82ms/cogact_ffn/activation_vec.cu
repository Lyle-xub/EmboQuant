#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int partials = 128;
constexpr int threads = 256;

__device__ __forceinline__ float warpmax(float v) {
    for (int offset=16;offset;offset/=2) v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,offset));
    return v;
}

__device__ __forceinline__ float2 values(unsigned x) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x));
}

__device__ __forceinline__ float peak_of_pair(unsigned x) {
    float2 v=values(x);
    return fmaxf(fabsf(v.x),fabsf(v.y));
}

__global__ void cogact_bf16x8_peaks(const uint4* x,float* out,int count) {
    float v=0.f;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=blockDim.x*gridDim.x) {
        const uint4 p=x[i];
        v=fmaxf(v,fmaxf(fmaxf(peak_of_pair(p.x),peak_of_pair(p.y)),fmaxf(peak_of_pair(p.z),peak_of_pair(p.w))));
    }
    __shared__ float maxima[8];
    v=warpmax(v);
    if (threadIdx.x%32==0) maxima[threadIdx.x/32]=v;
    __syncthreads();
    if(threadIdx.x<32) {
        v=warpmax(threadIdx.x<8 ? maxima[threadIdx.x] : 0.f);
        if(threadIdx.x==0) out[blockIdx.x]=v;
    }
}

__device__ __forceinline__ unsigned pair8(unsigned bf2,float inv) {
    const float2 v=values(bf2);
    return __nv_cvt_float2_to_fp8x2(make_float2(v.x*inv,v.y*inv),__NV_SATFINITE,__NV_E4M3);
}

__global__ void cogact_bf16x8_e4m3(const uint4* x,uint2* y,const float* peaks,float* alpha,
                                    int count,float gain) {
    __shared__ float inv;
    if(threadIdx.x<32) {
        const int i=threadIdx.x;
        const float peak=warpmax(fmaxf(fmaxf(peaks[i],peaks[i+32]),fmaxf(peaks[i+64],peaks[i+96])));
        if(i==0) {
            const float scale=fmaxf(peak/448.f,1.e-9f);
            inv=1.f/scale;
            if(blockIdx.x==0) *alpha=scale*gain;
        }
    }
    __syncthreads();
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=blockDim.x*gridDim.x) {
        const uint4 p=x[i];
        y[i]=make_uint2(pair8(p.x,inv)|(pair8(p.y,inv)<<16),pair8(p.z,inv)|(pair8(p.w,inv)<<16));
    }
}
}

// ABI-compatible with the non-gated BF16 activation branch used by NativeE4M3.
extern "C" int thor_cog_fp8_quant(const void* x,void* y,float* peaks,float* alpha,int m,int k,
                                  float gain,int gated,cudaStream_t stream) {
    if(!x || !y || !peaks || !alpha || m<=0 || k<=0 || k%8 || gated ||
       reinterpret_cast<uintptr_t>(x)%16 || reinterpret_cast<uintptr_t>(y)%8) return cudaErrorInvalidValue;
    const int count=m*k/8;
    cogact_bf16x8_peaks<<<partials,threads,0,stream>>>(static_cast<const uint4*>(x),peaks,count);
    const int requested=(count+threads-1)/threads;
    cogact_bf16x8_e4m3<<<requested<384 ? requested : 384,threads,0,stream>>>(
        static_cast<const uint4*>(x),static_cast<uint2*>(y),peaks,alpha,count,gain);
    return cudaPeekAtLastError();
}
