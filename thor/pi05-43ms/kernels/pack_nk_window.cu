#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
namespace nk {
__device__ __forceinline__ __nv_bfloat162 from_bits(unsigned code) {
  __nv_bfloat162_raw raw;
  raw.x=code;
  raw.y=code>>16;
  return __nv_bfloat162(raw);
}

template<int Depth>
__device__ __forceinline__ __nv_bfloat162 normalized(unsigned p) {
  if constexpr (Depth<4) {
    constexpr unsigned base=0x4281u-(Depth-1)*0x100u;
    constexpr unsigned center= Depth==1 ? 0x4284u : Depth==2 ? 0x4190u : 0x40c0u;
    return __hsub2(from_bits((p<<1)|(base*0x10001u)),from_bits(center*0x10001u));
  } else {
    return __hadd2(__hsub2(from_bits((p&0x007f007fu)|0x40004000u),
                            from_bits(((~p)&0x00800080u)|0x40004000u)),
                   from_bits(0x3c003c00u));
  }
}

template<bool Odd>
__device__ __forceinline__ unsigned zip4(unsigned high,unsigned low) {
  constexpr unsigned hi=0xccccccccu;
  return Odd ? (high&hi)|((low>>2)&~hi) : ((high<<2)&hi)|(low&~hi);
}

template<int Depth>
__device__ __forceinline__ uint4 decode_16(const unsigned* words,__nv_bfloat162 s,__nv_bfloat162 c,int stride,int address,float inv) {
  unsigned p[Depth];
  #pragma unroll
  for (int d=0;d<Depth;++d) p[d]=words[d*stride+address];
  unsigned out[4]={};
  unsigned he=0,ho=0,le=0,lo=0;
  if constexpr (Depth>=2) {
    he=zip4<false>(p[0],p[1]);
    ho=zip4<true>(p[0],p[1]);
  }
  if constexpr (Depth==4) {
    le=zip4<false>(p[2],p[3]);
    lo=zip4<true>(p[2],p[3]);
  }
  #pragma unroll
  for (int i=0;i<8;++i) {
    unsigned q0,q1;
    if constexpr (Depth==1) {
      unsigned pair=(p[0]>>(4*i))&15u;
      q0=pair&3u;
      q1=pair>>2;
    } else {
      q0=(he>>(4*i))&15u;
      q1=(ho>>(4*i))&15u;
      if constexpr (Depth==3) {
        unsigned pair=(p[2]>>(4*i))&15u;
        q0=(q0<<2)|(pair&3u);
        q1=(q1<<2)|(pair>>2);
      }
      if constexpr (Depth==4) {
        q0=(q0<<4)|((le>>(4*i))&15u);
        q1=(q1<<4)|((lo>>(4*i))&15u);
      }
    }
    auto q=normalized<Depth>(q0|(q1<<16));
    auto v=__hfma2(q,s,c);
    auto data=make_float2(__bfloat162float(v.x)*inv,__bfloat162float(v.y)*inv);
    out[i/2]|=unsigned(__nv_cvt_float2_to_fp8x2(data,__NV_SATFINITE,__NV_E4M3))<<(16*(i%2));
  }
  return make_uint4(out[0],out[1],out[2],out[3]);
}

template<int Depth>
__device__ __forceinline__ unsigned pair_fp8(unsigned q0,unsigned q1,__nv_bfloat162 scale,
                                              __nv_bfloat162 center,float inv) {
    constexpr float step=1.f/(1<<(2*(Depth-1)));
    const auto normal=__floats2bfloat162_rn(float(q0)*step-(2.f-.5f*step),
                                            float(q1)*step-(2.f-.5f*step));
    const auto bf=__hfma2(normal,scale,center);
    return unsigned(__nv_cvt_float2_to_fp8x2(make_float2(__bfloat162float(bf.x)*inv,
                                                         __bfloat162float(bf.y)*inv),__NV_SATFINITE,__NV_E4M3));
}

__device__ __forceinline__ unsigned expand_selectors(unsigned x) {
    return (x&3u)|((x&12u)<<2)|((x&48u)<<4)|((x&192u)<<6);
}

template<int Depth>
__device__ __forceinline__ uint4 decode(const unsigned* src,int idx,int plane_size,
                                       __nv_bfloat162 scale,__nv_bfloat162 center,float inv) {
    if constexpr (Depth==1) {
        const unsigned p=src[idx];
        const unsigned palette=pair_fp8<1>(0,1,scale,center,inv)|(pair_fp8<1>(2,3,scale,center,inv)<<16);
        return make_uint4(__byte_perm(palette,0,expand_selectors(p)),
                          __byte_perm(palette,0,expand_selectors(p>>8)),
                          __byte_perm(palette,0,expand_selectors(p>>16)),
                          __byte_perm(palette,0,expand_selectors(p>>24)));
    } else {
        return decode_16<Depth>(src,scale,center,plane_size,idx,inv);
    }
}

template<int Depth,int Words,int Threads,bool Limited>
__global__ void qg128_nk_window(const unsigned* words,const __nv_bfloat16* scale,
                const __nv_bfloat16* center,const float* descale,uint4* out,
                int src_count,int begin,int count) {
    const float inv=1.f / *descale;
    for (int pos=(blockIdx.x*Threads+threadIdx.x)*Words;pos<count;
         pos+=gridDim.x*Threads*Words) {
        const int i=begin+pos;
        const auto s=__bfloat162bfloat162(scale[i/8]);
        const auto c=__bfloat162bfloat162(center[i/8]);
        #pragma unroll
        for (int j=0;j<Words;++j)
            out[pos+j]=decode<Depth>(words,i+j,src_count,s,c,inv);
        if constexpr(!Limited) break;
    }
}

template<int Depth,int Words,int Threads>
int emit(const unsigned* p,const __nv_bfloat16* s,const __nv_bfloat16* z,const float* gain,
         uint4* target,int src_count,int begin,int count,int max_ctas,cudaStream_t stream) {
    const int total=(count+Words*Threads-1)/(Words*Threads);
    if(max_ctas>0 && max_ctas<total)
      qg128_nk_window<Depth,Words,Threads,true><<<max_ctas,Threads,0,stream>>>(p,s,z,gain,target,src_count,begin,count);
    else
      qg128_nk_window<Depth,Words,Threads,false><<<total,Threads,0,stream>>>(p,s,z,gain,target,src_count,begin,count);
    return int(cudaPeekAtLastError());
}

template<int Depth>
int select(const unsigned* p,const __nv_bfloat16* s,const __nv_bfloat16* z,const float* d,
           uint4* y,int total,int begin,int count,int v,int cap,cudaStream_t stream) {
    #define W(Q,T) return emit<Depth,Q,T>(p,s,z,d,y,total,begin,count,cap,stream)
    switch(v) {
      case 0: W(1,128);
      case 1: W(2,128);
      case 2: W(4,128);
      case 3: W(8,128);
      case 4: W(2,256);
      case 5: W(4,256);
    }
    #undef W
    return int(cudaErrorInvalidValue);
}
} // namespace nk

extern "C" int thor_qg128_nk_window(const unsigned* p,const __nv_bfloat16* s,const __nv_bfloat16* z,
                                    const float* g,uint4* y,int k,int n,int offset,int width,
                                    int bits,int choice,int cap,cudaStream_t stream) {
    if (!p || !s || !z || !g || !y || k<128 || k%128 || n<1 || offset<0 || width<1 ||
        offset+width>n || cap<0) return int(cudaErrorInvalidValue);
    const int kw=k/16;
    #define D(B) return nk::select<B>(p,s,z,g,y,n*kw,offset*kw,width*kw,choice,cap,stream)
    switch(bits) {case 2:D(1);case 4:D(2);case 6:D(3);case 8:D(4);}
    #undef D
    return int(cudaErrorInvalidValue);
}
