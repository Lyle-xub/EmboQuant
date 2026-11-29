// SPDX-License-Identifier: Apache-2.0
// Progressive QG128 codes. The m16n8k16 BF16 atom uses the register convention
// of FlashRT's SM120 vision-attention implementation; all accumulators are FP32.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace flash_rt {
namespace slice_aware {
using bf = __nv_bfloat16;
using bf2 = __nv_bfloat162;

__device__ __forceinline__ bf2 packed(uint32_t x) {
  return *reinterpret_cast<bf2*>(&x);
}
__device__ __forceinline__ uint32_t word(bf2 x) {
  return *reinterpret_cast<uint32_t*>(&x);
}

template<int D>
__device__ __forceinline__ bf2 affine(uint32_t q, bf scale, bf center) {
  bf2 v;
  if constexpr(D < 4) {
    constexpr uint32_t magic = 0x4281u - (2*D-2)*0x80u;
    constexpr uint32_t offset = D==1 ? 0x4284u : D==2 ? 0x4190u : 0x40c0u;
    v=__hsub2(packed((q<<1)|(magic*0x10001u)),packed(offset*0x10001u));
  } else {
    uint32_t m=(q&0x007f007fu)|0x40004000u;
    uint32_t b=((~q)&0x00800080u)|0x40004000u;
    v=__hadd2(__hsub2(packed(m),packed(b)),packed(0x3c003c00u));
  }
  return __hfma2(v,__bfloat162bfloat162(scale),__bfloat162bfloat162(center));
}

template<int D,bool Zip=false>
__device__ __forceinline__ uint32_t decode(const uint32_t (&w)[D], int k, bf s, bf z) {
  uint32_t q=0;
  if constexpr (Zip && D>=2) {
    // Merge both planes for eight even and eight odd positions in parallel.
    // Per-MMA half-pair selection happens after this word operation.
    constexpr uint32_t hi=0xccccccccu,lo=~hi;
    uint32_t even=((w[0]<<2)&hi)|(w[1]&lo),odd=(w[0]&hi)|((w[1]>>2)&lo);
    q=((even>>(2*k))&15u)|(((odd>>(2*k))&15u)<<16);
    #pragma unroll
    for(int p=2;p<D;p++) {
      uint32_t digits=w[p]>>(2*k);
      q=(q<<2)|(digits&3u)|((digits&12u)<<14);
    }
  } else {
    #pragma unroll
    for(int plane=0;plane<D;plane++) {
      uint32_t digits=w[plane]>>(2*k);
      q=(q<<2)|(digits&3u)|((digits&12u)<<14);
    }
  }
  return word(affine<D>(q,s,z));
}

__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
               : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}

#ifdef FLASHRT_SLICE_ATOMS_ONLY
} // namespace slice_aware
} // namespace flash_rt
#else
__device__ __forceinline__ void copy16(void *dst,const void *src,int bytes) {
  uint32_t sh=__cvta_generic_to_shared(dst);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(sh),"l"(src),"r"(bytes));
}

template<int BT,int BN,int BK,int D>
struct Stage {
  alignas(16) bf a[BT][BK+8];
  alignas(16) uint32_t words[D][BK/16][BN];
};

template<int BT,int BN,int BK,int D>
__device__ __forceinline__ void load_stage(Stage<BT,BN,BK,D>& stage,const bf* x,const uint32_t* banks,
       int T,int N,int K,int PK,int t0,int n0,int k0) {
  int pn=(N+7)&~7;
  for(int i=threadIdx.x;i<BT*BK/8;i+=blockDim.x) {
    int r=i/(BK/8),c=i%(BK/8)*8;
    bool good=t0+r<T && k0+c<K;
    if((K&7)==0 && (reinterpret_cast<uintptr_t>(x)&15)==0) {
      const bf* src=good?x+static_cast<int64_t>(t0+r)*K+k0+c:x;
      copy16(&stage.a[r][c],src,good?16:0);
    } else {
      #pragma unroll
      for(int j=0;j<8;j++) stage.a[r][c+j]=(good && k0+c+j<K)?x[static_cast<int64_t>(t0+r)*K+k0+c+j]:__float2bfloat16(0.f);
    }
  }
  for(int i=threadIdx.x;i<D*(BK/16)*(BN/4);i+=blockDim.x) {
    int plane=i/((BK/16)*(BN/4)),r=i/(BN/4)%(BK/16),c=(i%(BN/4))*4;
    bool good=(k0/16+r)<(PK/16) && (n0+c)<pn;
    int64_t offset=(static_cast<int64_t>(plane)*(PK/16)+k0/16+r)*pn+n0+c;
    copy16(&stage.words[plane][r][c],good?banks+offset:banks,good?16:0);
  }
  asm volatile("cp.async.commit_group;");
}

template<int D,int BT,int BN,int BK,int WM,int WN,bool Zip=false,int Stages=2>
__global__ void slice_mma_sm120(const bf* __restrict__ x,const uint32_t* __restrict__ banks,
       const bf* __restrict__ scales,const bf* __restrict__ centers,const bf* __restrict__ bias,
       bf* __restrict__ y,int T,int N,int K,int PK) {
  extern __shared__ __align__(16) unsigned char storage[];
  auto* tile=reinterpret_cast<Stage<BT,BN,BK,D>*>(storage);
  const int t0=blockIdx.y*BT,n0=blockIdx.x*BN,pn=(N+7)&~7;
  const int lane=threadIdx.x&31,warp=threadIdx.x>>5,g=lane>>2,q=lane&3;
  const int rowbase=(warp/(BN/WN))*WM,colbase=(warp%(BN/WN))*WN;
  float sum[WM/16][WN/8][4]={};
  load_stage(tile[0],x,banks,T,N,K,PK,t0,n0,0);
  int tiles=(K+BK-1)/BK;
  if constexpr(Stages==3) {
    if(tiles>1)load_stage(tile[1],x,banks,T,N,K,PK,t0,n0,BK);
  }
  for(int it=0;it<tiles;it++) {
    if constexpr(Stages==3) {
      if(it+1<tiles)asm volatile("cp.async.wait_group 1;");
      else asm volatile("cp.async.wait_group 0;");
    } else asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    int k0=it*BK;
    if(it+Stages-1<tiles) load_stage(tile[(it+Stages-1)%Stages],x,banks,T,N,K,PK,t0,n0,k0+(Stages-1)*BK);
    auto& s=tile[it%Stages];
    bf scale[WN/8],center[WN/8];
    #pragma unroll
    for(int nj=0;nj<WN/8;nj++){
      int n=n0+colbase+nj*8+g;
      int64_t group=static_cast<int64_t>(k0/128)*pn+n;
      scale[nj]=n<N?scales[group]:__float2bfloat16(0.f);
      center[nj]=n<N?centers[group]:__float2bfloat16(0.f);
    }
    #pragma unroll
    for(int kk=0;kk<BK/16;kk++){
      uint32_t a[WM/16][4];
      #pragma unroll
      for(int mi=0;mi<WM/16;mi++){
        int r=rowbase+mi*16+g,k=kk*16+q*2;
        a[mi][0]=*reinterpret_cast<uint32_t*>(&s.a[r][k]);
        a[mi][1]=*reinterpret_cast<uint32_t*>(&s.a[r+8][k]);
        a[mi][2]=*reinterpret_cast<uint32_t*>(&s.a[r][k+8]);
        a[mi][3]=*reinterpret_cast<uint32_t*>(&s.a[r+8][k+8]);
      }
      #pragma unroll
      for(int nj=0;nj<WN/8;nj++){
        uint32_t w[D];
        #pragma unroll
        for(int p=0;p<D;p++)w[p]=s.words[p][kk][colbase+nj*8+g];
        uint32_t b0=decode<D,Zip>(w,q*2,scale[nj],center[nj]);
        uint32_t b1=decode<D,Zip>(w,8+q*2,scale[nj],center[nj]);
        #pragma unroll
        for(int mi=0;mi<WM/16;mi++)mma(sum[mi][nj],a[mi],b0,b1);
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for(int mi=0;mi<WM/16;mi++){
    #pragma unroll
    for(int nj=0;nj<WN/8;nj++){
      #pragma unroll
      for(int j=0;j<4;j++){
        int r=t0+rowbase+mi*16+g+8*(j/2),n=n0+colbase+8*nj+2*q+(j%2);
        if(r<T && n<N)y[static_cast<int64_t>(r)*N+n]=__float2bfloat16_rn(sum[mi][nj][j]+(bias?__bfloat162float(bias[n]):0.f));
      }
    }
  }
}

template<int D>
__global__ void slice_gemv_sm120(const bf* x,const uint32_t* words,const bf* scale,const bf* center,
                                 const bf* bias,bf* y,int N,int K,int PK) {
  // Four warps cooperate on 32 output columns without writing partials to DRAM.
  __shared__ float partial[4][32];
  int lane=threadIdx.x%32,warp=threadIdx.x/32,n=blockIdx.x*32+lane,pn=(N+7)&~7;
  float total=0.f;
  for(int kw=warp;n<N && kw<(K+15)/16;kw+=4){
    int idx=(kw/8)*pn+n;
    uint32_t w[D];
    #pragma unroll
    for(int p=0;p<D;p++)w[p]=words[(static_cast<int64_t>(p)*(PK/16)+kw)*pn+n];
    #pragma unroll
    for(int k=0;k<16;k+=2){
      bf2 weight=packed(decode<D>(w,k,scale[idx],center[idx]));
      float2 pair=__bfloat1622float2(weight);
      if(kw*16+k<K) total=fmaf(__bfloat162float(x[static_cast<int64_t>(blockIdx.y)*K+kw*16+k]),pair.x,total);
      if(kw*16+k+1<K) total=fmaf(__bfloat162float(x[static_cast<int64_t>(blockIdx.y)*K+kw*16+k+1]),pair.y,total);
    }
  }
  partial[warp][lane]=total;__syncthreads();
  if(!warp && n<N)y[static_cast<int64_t>(blockIdx.y)*N+n]=__float2bfloat16_rn(
    (partial[0][lane]+partial[1][lane])+(partial[2][lane]+partial[3][lane])+(bias?__bfloat162float(bias[n]):0.f));
}

template<int D,int BT,int BN,int BK,int WM,int WN,bool Zip,int Stages>
cudaError_t tiled(const bf* x,const uint32_t* w,const bf* s,const bf* z,const bf* b,bf* y,
                  int t,int n,int k,int pk,cudaStream_t stream) {
  constexpr int smem=Stages*sizeof(Stage<BT,BN,BK,D>);
  auto fn=slice_mma_sm120<D,BT,BN,BK,WM,WN,Zip,Stages>;
  if constexpr(smem>48*1024) {
    auto status=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
    if(status!=cudaSuccess)return status;
  }
  constexpr int threads=32*(BT/WM)*(BN/WN);
  fn<<<dim3((n+BN-1)/BN,(t+BT-1)/BT),threads,smem,stream>>>(x,w,s,z,b,y,t,n,k,pk);
  return cudaGetLastError();
}

template<int D>
cudaError_t launch(const bf* x,const uint32_t* w,const bf* s,const bf* z,const bf* b,bf* y,
            int t,int n,int k,int pk,cudaStream_t stream,int variant) {
  if (variant==1 || (!variant && t<=2)) {
    slice_gemv_sm120<D><<<dim3((n+31)/32,t),128,0,stream>>>(x,w,s,z,b,y,n,k,pk);
    return cudaGetLastError();
  } else if (variant==5) {
    return tiled<D,32,128,128,32,32,true,3>(x,w,s,z,b,y,t,n,k,pk,stream);
  } else if (variant==2 || ((!variant || variant==4) && t<=64)) {
    constexpr int bk=D<=2?128:64;
    if(variant==4)return tiled<D,32,128,bk,32,32,true,2>(x,w,s,z,b,y,t,n,k,pk,stream);
    return tiled<D,32,128,bk,32,32,false,2>(x,w,s,z,b,y,t,n,k,pk,stream);
  } else {
    if(variant==4)return tiled<D,64,128,64,32,32,true,2>(x,w,s,z,b,y,t,n,k,pk,stream);
    return tiled<D,64,128,64,32,32,false,2>(x,w,s,z,b,y,t,n,k,pk,stream);
  }
}
} // namespace slice_aware
} // namespace flash_rt

extern "C" int flashrt_slice_bf16_variant(const void *x,const int32_t *w,const void *s,const void *z,
    const void *b,void *y,int t,int n,int k,int pk,int bits,cudaStream_t stream,int variant) {
  using namespace flash_rt::slice_aware;
  if(!x||!w||!s||!z||!y||t<=0||n<=0||k<=0||pk<k||pk%128||variant<0||variant>5)return cudaErrorInvalidValue;
  #define CALL(D) launch<D>((const bf*)x,(const uint32_t*)w,(const bf*)s,(const bf*)z,(const bf*)b,(bf*)y,t,n,k,pk,stream,variant)
  switch(bits){case 2:return CALL(1);case 4:return CALL(2);case 6:return CALL(3);case 8:return CALL(4);default:return cudaErrorInvalidValue;}
  #undef CALL
}

extern "C" int flashrt_slice_bf16(const void *x,const int32_t *w,const void *s,const void *z,
    const void *b,void *y,int t,int n,int k,int pk,int bits,cudaStream_t stream) {
  return flashrt_slice_bf16_variant(x,w,s,z,b,y,t,n,k,pk,bits,stream,0);
}
#endif
