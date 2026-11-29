#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
using bf=__nv_bfloat16;

template<class T>
__global__ void qg128_swiglu_band_and_peak(const bf* gate_up,bf* compact,unsigned* peak,
                                          int count,int cols,int band) {
    float value=0.;
    for(int at=blockIdx.x*blockDim.x+threadIdx.x;at<count;at+=gridDim.x*blockDim.x) {
        const int row=at/cols,col=at%cols;
        const int src=row*(cols*2)+col;
        const float gate=float(T(float(gate_up[src])));
        const float up=float(T(float(gate_up[src+cols])));
        const float activated=float(T(gate/(1.f+expf(-gate))));
        const bf product=bf(float(T(activated*up)));
        compact[row*(cols*2)+band*cols+col]=product;
        value=fmaxf(value,fabsf(float(product)));
    }
    const int lane=threadIdx.x%32;
    for(int step=16;step;step/=2)value=fmaxf(value,__shfl_down_sync(0xffffffff,value,step));
    __shared__ float block_max[8];
    if(lane==0)block_max[threadIdx.x/32]=value;
    __syncthreads();
    if(threadIdx.x==0) {
        float largest=0.f;
        for(int warp=0;warp<8;++warp)largest=fmaxf(largest,block_max[warp]);
        atomicMax(peak,__float_as_uint(largest));
    }
}

__global__ void qg128_swiglu_compact_fp8(const bf* compact,const float* peak,float* gain,uint8_t* out,int count) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const float scale=fmaxf(*peak,1.e-9f)/448.f;
    if(i==0)*gain=scale;
    if(i<count)out[i]=__nv_cvt_float_to_fp8(float(compact[i])/scale,__NV_SATFINITE,__NV_E4M3);
}
}

extern "C" int qg128_swiglu_band(const bf* gate_up,bf* compact,float* peak,int rows,int cols,int band,
                                int dtype,cudaStream_t stream) {
    if(rows<1||cols<1||band<0||band>1||dtype<0||dtype>2)return cudaErrorInvalidValue;
    const int count=rows*cols;
    auto address=reinterpret_cast<unsigned*>(peak);
    const dim3 grid(min(256,(count+255)/256));
    if(dtype==0)qg128_swiglu_band_and_peak<float><<<grid,256,0,stream>>>(gate_up,compact,address,count,cols,band);
    else if(dtype==1)qg128_swiglu_band_and_peak<bf><<<grid,256,0,stream>>>(gate_up,compact,address,count,cols,band);
    else qg128_swiglu_band_and_peak<__half><<<grid,256,0,stream>>>(gate_up,compact,address,count,cols,band);
    return cudaGetLastError();
}

extern "C" int qg128_swiglu_packet(const bf* compact,const float* peak,float* gain,uint8_t* out,
                                  int count,cudaStream_t stream) {
    if(count<=0)return cudaErrorInvalidValue;
    qg128_swiglu_compact_fp8<<<(count+255)/256,256,0,stream>>>(compact,peak,gain,out,count);
    return cudaGetLastError();
}
