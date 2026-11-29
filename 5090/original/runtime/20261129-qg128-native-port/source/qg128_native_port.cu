#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
__global__ void reduce_qg128_native_partials(const float* parts,const float* act_scale,
                                            const float* weight_scale,const __nv_bfloat16* bias,
                                            __nv_bfloat16* out,int count,int width,int splits) {
    const int at=blockIdx.x*blockDim.x+threadIdx.x;
    if(at>=count)return;
    float sum=0.f;
    for(int i=0;i<splits;++i)sum+=parts[i*static_cast<size_t>(count)+at];
    const float value=sum*(*act_scale)*(*weight_scale)+(bias ? __bfloat162float(bias[at%width]) : 0.f);
    out[at]=__float2bfloat16_rn(value);
}

__global__ void finish_qg128_native_output(const __nv_bfloat16* src,__nv_bfloat16* dst,
                                           const __nv_bfloat16* bias,int cols,int band,int count) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    const int c=i%cols;
    const int n=band<0 ? c : c% (cols/2)+band*(cols/2)+(c>=cols/2 ? cols : 0);
    const int out=band<0 ? i : (i/cols)*(cols*2)+n;
    dst[out]=bias ? __hadd(src[i],bias[n]) : src[i];
}
}

extern "C" int qg128_native_reduce(const float* parts,const float* act_scale,const float* weight_scale,
                                  const __nv_bfloat16* bias,__nv_bfloat16* out,int count,int width,
                                  int splits,cudaStream_t stream) {
    if (count<=0 || width<=0 || splits<=0)return cudaErrorInvalidValue;
    reduce_qg128_native_partials<<<(count+255)/256,256,0,stream>>>(
        parts,act_scale,weight_scale,bias,out,count,width,splits);
    return cudaGetLastError();
}

extern "C" int qg128_native_finish(const __nv_bfloat16* src,__nv_bfloat16* dst,const __nv_bfloat16* bias,
                                  int rows,int cols,int band,cudaStream_t stream) {
    if(rows<=0 || cols<=0 || band < -1 || band>1)return cudaErrorInvalidValue;
    const int count=rows*cols;
    finish_qg128_native_output<<<(count+255)/256,256,0,stream>>>(src,dst,bias,cols,band,count);
    return cudaGetLastError();
}
