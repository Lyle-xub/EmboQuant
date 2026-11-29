#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
using bf=__nv_bfloat16;
template<class T> __device__ float reads(const T* x,int i) { return x ? float(x[i]) : 0.f; }
template<class T> __device__ T cast(float x) { return T(x); }
template<class T> __device__ float activation(const T* x,const T* up,int i) {
    const float a=reads(x,i);
    if(up) {
        const float s=float(cast<T>(a/(1.f+expf(-a))));
        return float(cast<bf>(float(cast<T>(s*reads(up,i)))));
    }
    const float g=.5f*a*(1.f+tanhf(.7978845608f*(a+.044715f*a*a*a)));
    return float(cast<bf>(float(cast<T>(g))));
}

template<class T>
__global__ void qg128_fused_act_peak(const T* x,const T* up,unsigned* max_bits,int count) {
    __shared__ float scratch[256];
    const int tx=threadIdx.x;
    float peak=0.f;
    for(int i=blockIdx.x*blockDim.x+tx;i<count;i+=gridDim.x*blockDim.x)
        peak=fmaxf(peak,fabsf(activation(x,up,i)));
    scratch[tx]=peak;
    __syncthreads();
    for(int s=128;s;s/=2) {
        if(tx<s)scratch[tx]=fmaxf(scratch[tx],scratch[tx+s]);
        __syncthreads();
    }
    if(tx==0)atomicMax(max_bits,__float_as_uint(scratch[0]));
}

template<class T>
__global__ void qg128_fused_act_a8(const T* x,const T* up,uint8_t* out,float* gain,const float* peak,int count) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const float g=fmaxf(*peak,1.e-9f)/448.f;
    if(i==0)*gain=g;
    if(i<count)out[i]=__nv_cvt_float_to_fp8(activation(x,up,i)/g,__NV_SATFINITE,__NV_E4M3);
}

__device__ uint8_t scale_ceil(float v) {
    if(v<=0.f)return 0;
    if(v>240.f)return 0xfe;
    unsigned bits=__float_as_uint(v);
    int e=int((bits>>23)&255)-120;
    if(e<=0)return min(8,max(1,int(ceilf(v*512.f))));
    int m=((bits&0x7fffff)+0xfffff)>>20;
    if(m==8){m=0;++e;}
    return e>=15 ? 0xfe : (e<<3)|m;
}

__device__ float scale_value(uint8_t v) {
    const int e=(v>>3)&15,m=v&7;
    return e ? ldexpf(1.f+m*.125f,e-7) : m*(1.f/512.f);
}

__device__ uint8_t nibble(float v) {
    const float a=fabsf(v);
    return unsigned(a>=.25f)+unsigned(a>=.75f)+unsigned(a>=1.25f)+unsigned(a>=1.75f)
           +unsigned(a>=2.5f)+unsigned(a>=3.5f)+unsigned(a>=5.f)+(v<0.f ? 8 : 0);
}

template<class T>
__global__ void qg128_fused_act_a4(const T* x,const T* up,uint8_t* out,uint8_t* sf,
                                  int rows,int cols,int skinny) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int groups=cols/16;
    if(i>=rows*groups)return;
    const int row=i/groups,b=i%groups;
    float v[16],peak=0.f;
    #pragma unroll
    for(int j=0;j<16;++j) {
        v[j]=activation(x,up,i*16+j);
        peak=fmaxf(peak,fabsf(v[j]));
    }
    const uint8_t code=scale_ceil(peak/6.f);
    const float s=scale_value(code);
    const float inv=s>0.f ? 1.f/s : 0.f;
    const int swz=(row/128*(groups/4)+b/4)*512+(row%32)*16+(row/32%4)*4+b%4;
    sf[skinny ? i : swz]=code;
    #pragma unroll
    for(int j=0;j<8;++j)out[i*8+j]=nibble(v[2*j]*inv)|(nibble(v[2*j+1]*inv)<<4);
}

template<class T>
int pack(const void* x,const void* up,uint8_t* out,void* meta,float* peak,
         int rows,int cols,int bits,int skinny,cudaStream_t stream) {
    const T* input=static_cast<const T*>(x);
    const T* gate=static_cast<const T*>(up);
    if(bits>4) {
        auto rc=cudaMemsetAsync(peak,0,4,stream);
        if(rc!=cudaSuccess)return rc;
        const int count=rows*cols;
        qg128_fused_act_peak<<<min((count+255)/256,128),256,0,stream>>>(
            input,gate,reinterpret_cast<unsigned*>(peak),count);
        qg128_fused_act_a8<<<(count+255)/256,256,0,stream>>>(
            input,gate,out,static_cast<float*>(meta),peak,count);
    } else {
        qg128_fused_act_a4<<<(rows*(cols/16)+127)/128,128,0,stream>>>(
            input,gate,out,static_cast<uint8_t*>(meta),rows,cols,skinny);
    }
    return cudaGetLastError();
}

struct SplitInputs {
    const float* parts;
    const float* act_scale;
    const float* weight_scale;
    const bf* bias;
    int splits;
};

template<class T,bool Split=false,class Delta=T>
__global__ void qg128_residual_norm(const T* base,const Delta* delta,const T* add_bias,const T* w,const T* b,
                                    const T* scale,const T* shift,T* sum_out,T* norm_out,int width,
                                    int rms,float eps,SplitInputs projection = {}) {
    __shared__ float totals[256],square[256];
    const int row=blockIdx.x,tx=threadIdx.x,first=row*width;
    float sum=0.f,sq=0.f;
    for(int j=tx;j<width;j+=blockDim.x) {
        const int i=first+j;
        float value;
        if constexpr(Split) {
            float partial=0.f;
            for(int split=0;split<projection.splits;++split)
                partial+=projection.parts[size_t(split)*(gridDim.x*width)+i];
            // Preserve the separate multiplies/add of the old split epilogue
            // before the intermediate BF16 rounding.
            const float scaled=__fmul_rn(__fmul_rn(partial,*projection.act_scale),*projection.weight_scale);
            const float dot=__fadd_rn(scaled,reads(projection.bias,j));
            value=float(cast<T>(float(cast<bf>(dot))));
        } else {
            value=float(cast<T>(reads(delta,i)));
        }
        const float d=float(cast<T>(value+reads(add_bias,j)));
        const T stored=cast<T>(reads(base,i)+d);
        sum_out[i]=stored;
        const float v=float(stored);
        sum+=v;sq+=v*v;
    }
    if(!norm_out)return;
    totals[tx]=sum;square[tx]=sq;
    __syncthreads();
    for(int step=128;step;step/=2) {
        if(tx<step){totals[tx]+=totals[tx+step];square[tx]+=square[tx+step];}
        __syncthreads();
    }
    const float mean=rms ? 0.f : totals[0]/width;
    const float inv=rsqrtf(fmaxf(0.f,square[0]/width-mean*mean)+eps);
    for(int j=tx;j<width;j+=blockDim.x) {
        const float n=(float(sum_out[first+j])-mean)*inv;
        const float weighted=n*(w ? reads(w,j) : 1.f)+reads(b,j);
        norm_out[first+j]=cast<T>(weighted*(1.f+reads(scale,j))+reads(shift,j));
    }
}

template<class T,bool Split=false,class Delta=T>
int norm(const void* base,const void* delta,const void* add_bias,const void* w,const void* b,
         const void* scale,const void* shift,void* sum,void* out,int rows,int width,int rms,float eps,
         cudaStream_t stream,SplitInputs projection = {}) {
    auto x=static_cast<const T*>(base),bias=static_cast<const T*>(add_bias);
    auto d=static_cast<const Delta*>(delta);
    auto weight=static_cast<const T*>(w),bias_norm=static_cast<const T*>(b);
    auto style_scale=static_cast<const T*>(scale),style_shift=static_cast<const T*>(shift);
    if constexpr(Split) {
        qg128_residual_norm<T,true><<<rows,256,0,stream>>>(x,d,bias,weight,bias_norm,style_scale,
            style_shift,static_cast<T*>(sum),static_cast<T*>(out),width,rms,eps,projection);
    } else {
        qg128_residual_norm<T,false,Delta><<<rows,256,0,stream>>>(x,d,bias,weight,bias_norm,style_scale,
            style_shift,static_cast<T*>(sum),static_cast<T*>(out),width,rms,eps);
    }
    return cudaGetLastError();
}
}

extern "C" int qg128_groot_bf16_resnorm(void* base,const void* delta,const void* bias,
                                        const void* scale,const void* shift,void* out,int rows,int width,
                                        float eps,cudaStream_t stream) {
    if(!base||!delta||!bias||rows<1||width<1||(!scale!=!shift)) return cudaErrorInvalidValue;
    return norm<__half,false,bf>(base,delta,bias,nullptr,nullptr,scale,shift,base,out,rows,width,0,eps,stream);
}

extern "C" int qg128_port_produce(const void* x,const void* up,uint8_t* out,void* meta,float* peak,
                                 int rows,int cols,int bits,int skinny,int dtype,cudaStream_t stream) {
    if(rows<1||cols<1||cols%128||dtype<0||dtype>2)return cudaErrorInvalidValue;
    if(dtype==0)return pack<float>(x,up,out,meta,peak,rows,cols,bits,skinny,stream);
    if(dtype==1)return pack<bf>(x,up,out,meta,peak,rows,cols,bits,skinny,stream);
    return pack<__half>(x,up,out,meta,peak,rows,cols,bits,skinny,stream);
}

extern "C" int qg128_port_resnorm(const void* base,const void* delta,const void* add_bias,
    const void* w,const void* b,const void* scale,const void* shift,void* sum,void* out,int rows,
    int width,int rms,int dtype,float eps,cudaStream_t stream) {
    if(rows<1||width<1||dtype<0||dtype>2)return cudaErrorInvalidValue;
    if(dtype==0)return norm<float>(base,delta,add_bias,w,b,scale,shift,sum,out,rows,width,rms,eps,stream);
    if(dtype==1)return norm<bf>(base,delta,add_bias,w,b,scale,shift,sum,out,rows,width,rms,eps,stream);
    return norm<__half>(base,delta,add_bias,w,b,scale,shift,sum,out,rows,width,rms,eps,stream);
}

extern "C" int qg128_port_split_resnorm(const void* base,const float* partials,const float* a_gain,
    const float* w_gain,const bf* proj_bias,const void* add_bias,const void* w,const void* b,
    const void* scale,const void* shift,void* sum,void* out,int rows,int width,int splits,
    int dtype,float eps,cudaStream_t stream) {
    if(rows<1||width<1||splits<1||dtype<0||dtype>2)return cudaErrorInvalidValue;
    const SplitInputs projection{partials,a_gain,w_gain,proj_bias,splits};
    if(dtype==0)return norm<float,true>(base,nullptr,add_bias,w,b,scale,shift,sum,out,rows,width,0,eps,stream,projection);
    if(dtype==1)return norm<bf,true>(base,nullptr,add_bias,w,b,scale,shift,sum,out,rows,width,0,eps,stream,projection);
    return norm<__half,true>(base,nullptr,add_bias,w,b,scale,shift,sum,out,rows,width,0,eps,stream,projection);
}
