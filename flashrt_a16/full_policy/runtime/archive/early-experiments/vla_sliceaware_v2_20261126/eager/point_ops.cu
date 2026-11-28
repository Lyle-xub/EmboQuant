#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

using at::Tensor;
template<class T> __device__ inline float read(const void* p,int64_t i) {
    return static_cast<float>(static_cast<const T*>(p)[i]);
}
__device__ inline float scalar(const void* p,int64_t i,int kind) {
    if(kind==0)return read<float>(p,i);
    if(kind==1)return read<at::BFloat16>(p,i);
    return read<at::Half>(p,i);
}
int kind(const Tensor& t) {
    switch(t.scalar_type()){
        case at::kFloat:return 0;
        case at::kBFloat16:return 1;
        case at::kHalf:return 2;
        default:TORCH_CHECK(false,"Unsupported activation or weight dtype");
    }
}
struct Layout4 {int64_t b,h,t,d;};
Layout4 layout(const Tensor& x) {return {x.stride(0),x.stride(1),x.stride(2),x.stride(3)};}

template<class T,class I>
__global__ void rope_kernel(const T* q,const T* k,const I* positions,const void* cache,T* oq,T* ok,
    int hq,int hk,int tokens,int d,Layout4 qs,Layout4 ks,int entries,int cache_kind,
    int64_t pb,int64_t pl,int64_t c0,int64_t c1) {
    int token=blockIdx.x,head=blockIdx.y,b=blockIdx.z;
    int64_t p=positions[b*pb+token*pl];
    CUDA_KERNEL_ASSERT(p>=-entries && p<entries);
    if(p<0)p+=entries;
    const bool is_q=head<hq;
    int h=is_q?head:head-hq;
    Layout4 s=is_q?qs:ks;
    const T* x=is_q?q:k;
    T* out=is_q?oq:ok;
    int64_t loc=b*s.b+h*s.h+token*s.t;
    int64_t dest=(static_cast<int64_t>(b*(is_q?hq:hk)+h)*tokens+token)*d;
    for(int i=threadIdx.x;i<d/2;i+=blockDim.x) {
        float a=x[loc+i*s.d],v=x[loc+(i+d/2)*s.d];
        float cos=scalar(cache,p*c0+i*c1,cache_kind),sin=scalar(cache,p*c0+(i+d/2)*c1,cache_kind);
        out[dest+i]=static_cast<T>(__fsub_rn(__fmul_rn(a,cos),__fmul_rn(v,sin)));
        out[dest+i+d/2]=static_cast<T>(__fadd_rn(__fmul_rn(v,cos),__fmul_rn(a,sin)));
    }
}

std::tuple<Tensor,Tensor> rotate_cuda(const Tensor& q,const Tensor& k,const Tensor& pos,const Tensor& cache) {
    TORCH_CHECK(q.is_cuda() && q.device()==k.device() && q.device()==pos.device() && q.device()==cache.device(),
                "Input device mismatch");
    TORCH_CHECK(q.dim()==4 && k.dim()==4 && pos.dim()==2 && cache.dim()==2,"Wrong rotary rank");
    auto b=q.size(0),hq=q.size(1),t=q.size(2),d=q.size(3),hk=k.size(1);
    TORCH_CHECK(b==k.size(0) && b==pos.size(0) && t==k.size(2) && t==pos.size(1) &&
                d==k.size(3) && d==cache.size(1) && d>0 && d%2==0 && q.scalar_type()==k.scalar_type(),"Wrong rotary shape");
    TORCH_CHECK(pos.scalar_type()==at::kLong || pos.scalar_type()==at::kInt,"Position IDs must be int32/int64");
    c10::cuda::CUDAGuard guard(q.device());
    auto oq=at::empty(q.sizes(),q.options()),ok=at::empty(k.sizes(),k.options());
    if(q.numel()==0 || k.numel()==0)return {oq,ok};
    auto stream=c10::cuda::getCurrentCUDAStream(q.get_device());int ck=kind(cache);
    const dim3 grid(t,hq+hk,b);
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf,at::kBFloat16,q.scalar_type(),"pi05_eager_rope",[&]{
        auto issue=[&](auto* ids){
            rope_kernel<<<grid,128,0,stream>>>(q.data_ptr<scalar_t>(),k.data_ptr<scalar_t>(),ids,cache.data_ptr(),
                oq.data_ptr<scalar_t>(),ok.data_ptr<scalar_t>(),hq,hk,t,d,layout(q),layout(k),cache.size(0),ck,
                pos.stride(0),pos.stride(1),cache.stride(0),cache.stride(1));
        };
        if(pos.scalar_type()==at::kLong)issue(pos.data_ptr<int64_t>());else issue(pos.data_ptr<int32_t>());
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {oq,ok};
}

template<class T,bool Reduce>
__global__ void rms_kernel(const T* x,const float* saved,const void* params,T* y,
    int d,int t,int64_t s0,int64_t s1,int64_t s2,int mk,float eps,bool adaptive) {
    int row=blockIdx.x, lane=threadIdx.x;
    int64_t start=static_cast<int64_t>(row)*d;
    __shared__ float sums[8];
    float inv;
    if constexpr(Reduce) {
        float ss=0;
        for(int i=lane;i<d;i+=256){float v=x[start+i];ss=__fadd_rn(ss,__fmul_rn(v,v));}
        for(int step=16;step;step/=2)ss+=__shfl_down_sync(0xffffffff,ss,step);
        if((lane%32)==0)sums[lane/32]=ss;
        __syncthreads();
        if(lane<32) {
            ss=lane<8?sums[lane]:0;
            for(int step=16;step;step/=2)ss+=__shfl_down_sync(0xffffffff,ss,step);
            if(lane==0)sums[0]=rsqrtf(ss/d+eps);
        }
        __syncthreads();
        inv=sums[0];
    } else inv=saved[row];
    const int64_t off=adaptive?row/t*s0+row%t*s1:0;
    for(int i=lane;i<d;i+=256){
        float val=__fmul_rn(static_cast<float>(x[start+i]),inv);
        float g=scalar(params,off+i*s2,mk);
        val=__fmul_rn(val,__fadd_rn(1.0f,g));
        if(adaptive)val=__fadd_rn(val,scalar(params,off+(i+d)*s2,mk));
        y[start+i]=static_cast<T>(val);
    }
}

template<bool Reduce>
Tensor normalize(const Tensor& x,const Tensor& saved,const Tensor& params,double eps,bool adaptive) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim()==3 && x.device()==params.device(),"Invalid RMSNorm operand");
    const auto b=x.size(0),t=x.size(1),d=x.size(2);
    TORCH_CHECK(d>0 && d<=32768,"Invalid RMS width");
    if(adaptive) {
        TORCH_CHECK(params.dim()==3 && params.size(0)==b && (params.size(1)==1 || params.size(1)==t)
                    && params.size(2)==3*d,"Invalid modulation shape");
    } else {
        TORCH_CHECK(params.dim()==1 && params.size(0)==d,"Invalid RMS scale");
    }
    if constexpr(!Reduce) {
        TORCH_CHECK(saved.device()==x.device() && saved.is_contiguous() && saved.scalar_type()==at::kFloat &&
                    saved.numel()==b*t,"Invalid RMS reciprocal");
    }
    c10::cuda::CUDAGuard guard(x.device());
    auto out=at::empty(x.sizes(),x.options());
    if(x.numel()==0)return out;
    auto stream=c10::cuda::getCurrentCUDAStream(x.get_device());
    const int64_t s0=adaptive?params.stride(0):0,s1=adaptive&&params.size(1)!=1?params.stride(1):0,s2=params.stride(-1);
    auto p=Reduce?nullptr:saved.data_ptr<float>();int mk=kind(params);
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf,at::kBFloat16,x.scalar_type(),"pi05_eager_rms",[&]{
        rms_kernel<scalar_t,Reduce><<<b*t,256,0,stream>>>(x.data_ptr<scalar_t>(),p,params.data_ptr(),
            out.data_ptr<scalar_t>(),d,t,s0,s1,s2,mk,static_cast<float>(eps),adaptive);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
Tensor affine_cuda(const Tensor& x,const Tensor& inv,const Tensor& mod,bool adaptive) {
    return normalize<false>(x,inv,mod,0.,adaptive);
}
Tensor rms_cuda(const Tensor& x,const Tensor& params,double eps,bool adaptive) {
    return normalize<true>(x,{},params,eps,adaptive);
}
