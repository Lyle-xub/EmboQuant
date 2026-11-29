#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>

namespace {
enum DType { F32=0, BF16=1, F16=2 };

__device__ float load_value(const void* ptr,int kind,int i) {
    if(kind==F32) return static_cast<const float*>(ptr)[i];
    if(kind==BF16) return __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[i]);
    return __half2float(static_cast<const __half*>(ptr)[i]);
}

__device__ void store_value(void* ptr,int kind,int i,float value) {
    if(kind==F32) static_cast<float*>(ptr)[i]=value;
    else if(kind==BF16) static_cast<__nv_bfloat16*>(ptr)[i]=__float2bfloat16_rn(value);
    else static_cast<__half*>(ptr)[i]=__float2half_rn(value);
}

__global__ void qg128_cogact_residual_layernorm(const void* x,const void* y,const void* w,const void* b,
                                              void* residual,void* normalized,int width,int x_kind,
                                              int y_kind,int w_kind,int b_kind,int residual_kind,
                                              int norm_kind,float eps) {
    using Reduce=cub::BlockReduce<float,128>;
    __shared__ typename Reduce::TempStorage scratch;
    __shared__ float mean,inv;
    extern __shared__ float row[];
    const int start=blockIdx.x*width;
    float sum=0.f;
    for(int j=threadIdx.x;j<width;j+=128) {
        const int i=start+j;
        const float value=load_value(x,x_kind,i)+load_value(y,y_kind,i);
        store_value(residual,residual_kind,i,value);
        const float rounded=residual_kind==BF16 ? __bfloat162float(__float2bfloat16_rn(value)) :
            residual_kind==F16 ? __half2float(__float2half_rn(value)) : value;
        row[j]=rounded;
        sum+=rounded;
    }
    const float total=Reduce(scratch).Sum(sum);
    if(threadIdx.x==0) mean=total/width;
    __syncthreads();
    float sq=0.f;
    for(int j=threadIdx.x;j<width;j+=128) {
        const float centered=row[j]-mean;
        sq=fmaf(centered,centered,sq);
    }
    const float variance=Reduce(scratch).Sum(sq);
    if(threadIdx.x==0) inv=rsqrtf(variance/width+eps);
    __syncthreads();
    for(int j=threadIdx.x;j<width;j+=128) {
        float result=(row[j]-mean)*inv;
        if(w) result*=load_value(w,w_kind,j);
        if(b) result+=load_value(b,b_kind,j);
        store_value(normalized,norm_kind,start+j,result);
    }
}

__global__ void qg128_groot_cast_bias(const __nv_bfloat16* x,const __half* bias,__half* out,
                                    int size,int width,bool gelu) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=size) return;
    const __half rounded=__float2half_rn(__bfloat162float(x[i]));
    const __half with_bias=__hadd(rounded,bias[i%width]);
    if(gelu) {
        const float a=__half2float(with_bias);
        out[i]=__float2half_rn(.5f*a*(1.f+tanhf(.7978845608f*(a+.044715f*a*a*a))));
    } else {
        out[i]=with_bias;
    }
}

struct QkvEpilogue {
    const __nv_bfloat16* input[3];
    const __half* bias[3];
    __half* output[3];
};

__global__ void qg128_groot_qkv_cast_bias(QkvEpilogue p,int count,int width) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int part=blockIdx.y;
    if(i<count) {
        const auto value=__float2half_rn(__bfloat162float(p.input[part][i]));
        p.output[part][i]=__hadd(value,p.bias[part][i%width]);
    }
}
}

extern "C" int qg128_cogact_resnorm(const void* x,const void* y,const void* w,const void* b,
                                    void* residual,void* norm,int rows,int width,int x_kind,
                                    int y_kind,int w_kind,int b_kind,int residual_kind,int norm_kind,
                                    float eps,cudaStream_t stream) {
    if(!x||!y||!residual||!norm||rows<=0||width<=0||width>4096) return cudaErrorInvalidValue;
    qg128_cogact_residual_layernorm<<<rows,128,width*sizeof(float),stream>>>(x,y,w,b,residual,norm,
        width,x_kind,y_kind,w_kind,b_kind,residual_kind,norm_kind,eps);
    return cudaGetLastError();
}

extern "C" int qg128_groot_epilogue(const __nv_bfloat16* x,const __half* bias,__half* out,
                                    int rows,int width,bool gelu,cudaStream_t stream) {
    if(!x||!bias||!out||rows<=0||width<=0) return cudaErrorInvalidValue;
    const int size=rows*width;
    qg128_groot_cast_bias<<<(size+255)/256,256,0,stream>>>(x,bias,out,size,width,gelu);
    return cudaGetLastError();
}

extern "C" int qg128_groot_qkv(const __nv_bfloat16* q,const __nv_bfloat16* k,const __nv_bfloat16* v,
                               const __half* qb,const __half* kb,const __half* vb,
                               __half* qs,__half* ks,__half* vs,int rows,int width,cudaStream_t stream) {
    if(!q||!k||!v||!qb||!kb||!vb||!qs||!ks||!vs||rows<=0||width<=0) return cudaErrorInvalidValue;
    const int count=rows*width;
    qg128_groot_qkv_cast_bias<<<dim3((count+255)/256,3),256,0,stream>>>(
        QkvEpilogue{{q,k,v},{qb,kb,vb},{qs,ks,vs}},count,width);
    return cudaGetLastError();
}
