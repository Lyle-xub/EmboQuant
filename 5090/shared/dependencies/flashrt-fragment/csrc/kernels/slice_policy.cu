// FlashRT inference primitives for the CogACT and GR00T shared-plane ports.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cub/block/block_reduce.cuh>
#include <math.h>

namespace {
enum Kind { F32=0, BF16=1, F16=2 };

__device__ __forceinline__ float load(const void *p, int kind, int i) {
  if (kind==F32) return static_cast<const float*>(p)[i];
  if (kind==BF16) return __bfloat162float(static_cast<const __nv_bfloat16*>(p)[i]);
  return __half2float(static_cast<const __half*>(p)[i]);
}

__device__ __forceinline__ void store(void *p, int kind, int i, float value) {
  if (kind==F32) static_cast<float*>(p)[i]=value;
  else if (kind==BF16) static_cast<__nv_bfloat16*>(p)[i]=__float2bfloat16(value);
  else static_cast<__half*>(p)[i]=__float2half(value);
}

__global__ void flashrt_policy_norm(const void *x,const void *w,const void *b,void *out,
                                   int d,int xkind,int wkind,int bkind,int okind,float eps,bool rms) {
  using Reduce=cub::BlockReduce<float,128>;
  __shared__ typename Reduce::TempStorage scratch;
  __shared__ float mean,inv;
  const int start=blockIdx.x*d;
  float sum=0;
  if (!rms) {
    for(int j=threadIdx.x;j<d;j+=blockDim.x)sum+=load(x,xkind,start+j);
    float total=Reduce(scratch).Sum(sum);
    if(threadIdx.x==0)mean=total/d;
  } else if(threadIdx.x==0) mean=0;
  __syncthreads();
  float ss=0;
  for(int j=threadIdx.x;j<d;j+=blockDim.x) {
    const float v=load(x,xkind,start+j)-mean;
    ss=fmaf(v,v,ss);
  }
  float total=Reduce(scratch).Sum(ss);
  if(threadIdx.x==0)inv=rsqrtf(total/d+eps);
  __syncthreads();
  for(int j=threadIdx.x;j<d;j+=blockDim.x) {
    float v=(load(x,xkind,start+j)-mean)*inv;
    // Llama/Qwen HF RMSNorm rounds the normalized activations to their
    // input dtype before the learned scale multiplies them.
    if (rms && xkind==BF16) v=__bfloat162float(__float2bfloat16(v));
    if (rms && xkind==F16) v=__half2float(__float2half(v));
    if(w)v*=load(w,wkind,j);
    if(b)v+=load(b,bkind,j);
    store(out,okind,start+j,v);
  }
}

__global__ void flashrt_policy_pointwise(const void *x,const void *y,void *out,int n,int xkind,int ykind,int okind,int op) {
  const int i=blockDim.x*blockIdx.x+threadIdx.x;
  if(i>=n)return;
  const float a=load(x,xkind,i);
  float value;
  if(op==0)value=a+load(y,ykind,i);
  else if(op==1)value=.5f*a*(1.f+tanhf(.7978845608028654f*(a+.044715f*a*a*a)));
  else if(op==2)value=.5f*a*(1.f+erff(a*.7071067811865475f));
  else value=a/(1.f+expf(-a));
  store(out,okind,i,value);
}

// One CTA per short bidirectional action row and head. Q,K,V remain in
// the physical joint projection buffer. No materialized QK or AV matrix.
__global__ void flashrt_cogact_attention(const void *qkv,void *out,int t,int h,int d,int kind,float scale) {
  const int batch=blockIdx.z,head=blockIdx.y,query=blockIdx.x;
  const int lane=threadIdx.x%32,warp=threadIdx.x/32;
  extern __shared__ float scores[];
  const int stride=h*d, base=batch*t*3*stride+head*d;
  for(int j=warp;j<t;j+=4){
    float dot=0;
    for(int c=lane;c<d;c+=32)
      dot=fmaf(load(qkv,kind,base+query*3*stride+c),load(qkv,kind,base+j*3*stride+stride+c),dot);
    for(int offset=16;offset;offset/=2)dot+=__shfl_down_sync(0xffffffff,dot,offset);
    if(lane==0)scores[j]=dot*scale;
  }
  __syncthreads();
  if(warp==0){
    float m=-INFINITY;
    for(int j=lane;j<t;j+=32)m=fmaxf(m,scores[j]);
    for(int offset=16;offset;offset/=2)m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,offset));
    float sum=0;
    for(int j=lane;j<t;j+=32){scores[j]=expf(scores[j]-m);sum+=scores[j];}
    for(int offset=16;offset;offset/=2)sum+=__shfl_xor_sync(0xffffffff,sum,offset);
    for(int j=lane;j<t;j+=32)scores[j]/=sum;
  }
  __syncthreads();
  for(int c=threadIdx.x;c<d;c+=blockDim.x){
    float value=0;
    for(int j=0;j<t;j++)value=fmaf(scores[j],load(qkv,kind,base+j*3*stride+2*stride+c),value);
    store(out,kind,((batch*t+query)*h+head)*d+c,value);
  }
}
}

extern "C" int slice_policy_norm(const void *x,const void *w,const void *b,void *o,
    int rows,int d,int xkind,int wkind,int bkind,int okind,float eps,int rms,cudaStream_t stream) {
  if(rows<=0 || d<=0 || !x || !o)return cudaErrorInvalidValue;
  flashrt_policy_norm<<<rows,128,0,stream>>>(x,w,b,o,d,xkind,wkind,bkind,okind,eps,rms);
  return cudaGetLastError();
}
extern "C" int slice_policy_pointwise(const void *x,const void *y,void *o,int n,int xkind,int ykind,int okind,int op,cudaStream_t stream) {
  if(n<=0 || !x || !o || op<0 || op>3 || (op==0 && !y))return cudaErrorInvalidValue;
  flashrt_policy_pointwise<<<(n+255)/256,256,0,stream>>>(x,y,o,n,xkind,ykind,okind,op);
  return cudaGetLastError();
}
extern "C" int slice_policy_attention(const void *qkv,void *o,int batch,int t,int heads,int d,int kind,float scale,cudaStream_t stream) {
  if(!qkv || !o || batch<=0 || t<=0 || t>512 || heads<=0 || d<=0 || d>256)return cudaErrorInvalidValue;
  flashrt_cogact_attention<<<dim3(t,heads,batch),128,t*sizeof(float),stream>>>(qkv,o,t,heads,d,kind,scale);
  return cudaGetLastError();
}
