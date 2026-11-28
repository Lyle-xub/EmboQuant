// Quantization-group resident, factorized FP32 LUT. One warp owns a token;
// lanes own adjacent output channels, preserving coalesced E,T,M byte reads.
// All slices reuse the same activation-only table; only two CTA barriers/QG.
#ifndef AMV_G
#define AMV_G 4
#endif
#ifndef AMV_QWARPS
#define AMV_QWARPS 4
#endif
#ifndef AMV_QMT
#define AMV_QMT 64
#endif
#ifndef AMV_QGROUP
#define AMV_QGROUP 128
#endif
#ifndef AMV_QUNROLL
#define AMV_QUNROLL 1
#endif
#ifndef AMV_STAGE_CODES
#define AMV_STAGE_CODES 0
#endif
#ifndef AMV_CHANNEL_LAYOUT
#define AMV_CHANNEL_LAYOUT 0
#endif
#ifndef AMV_WARP_PRIVATE
#define AMV_WARP_PRIVATE 0
#endif
#ifndef AMV_LOOKAHEAD
#define AMV_LOOKAHEAD 0
#endif
#ifndef AMV_CACHE_LOAD
#define AMV_CACHE_LOAD 0
#endif
#ifndef AMV_SWIZZLE
#define AMV_SWIZZLE 0
#endif
#ifndef AMV_META_LAYOUT
#define AMV_META_LAYOUT 0
#endif
#ifndef AMV_SLICE_SYNC
#define AMV_SLICE_SYNC 0
#endif
#ifndef AMV_CODE_BATCH
#define AMV_CODE_BATCH 1
#endif
#ifndef AMV_SPLIT_K
#define AMV_SPLIT_K 1
#endif
#ifndef AMV_SHUFFLE_BUILD
#define AMV_SHUFFLE_BUILD 0
#endif
#ifndef AMV_LOAD_CODE_DEFINED
#define AMV_LOAD_CODE_DEFINED
__device__ __forceinline__ unsigned amv_load_code(const unsigned char* ptr) {
 #if AMV_CACHE_LOAD==1
 unsigned v;asm("ld.global.ca.u8 %0, [%1];" : "=r"(v) : "l"(ptr));return v;
 #elif AMV_CACHE_LOAD==2
 unsigned v;asm("ld.global.cg.u8 %0, [%1];" : "=r"(v) : "l"(ptr));return v;
 #elif AMV_CACHE_LOAD==3
 unsigned v;asm("ld.global.nc.L1::evict_last.u8 %0, [%1];" : "=r"(v) : "l"(ptr));return v;
 #else
 return *ptr;
 #endif
}
#endif
extern "C" __global__ void amv_qgroup(
 const float* __restrict__ X,const unsigned char* __restrict__ P,
 const float* __restrict__ S,const float* __restrict__ A,
 const float* __restrict__ Bias,const unsigned char* __restrict__ Mask,
 float* __restrict__ Y,unsigned int* Counts,
 int N,int M,int K,int E,int QG,int Fixed) {
 constexpr int H=AMV_G==4?32:16, TG=AMV_QGROUP/AMV_G;
 constexpr int C=AMV_QMT/32, THREADS=AMV_QWARPS*32;
 extern __shared__ float L[];
 const int linear=blockIdx.y*gridDim.x+blockIdx.x;
 const int bx=AMV_SWIZZLE?linear/gridDim.y:blockIdx.x,by=AMV_SWIZZLE?linear%gridDim.y:blockIdx.y;
 const int lane=threadIdx.x%32,wn=threadIdx.x/32,n=by*AMV_QWARPS+wn;
 const int T=(K+AMV_G-1)/AMV_G,B=(K+AMV_QGROUP-1)/AMV_QGROUP;
 unsigned mask_bits=0;
 #pragma unroll
 for(int e=0;e<4;++e)if(e<Fixed && n<N && (!Mask || Mask[n*E+e]))mask_bits|=1u<<e;
 float acc[C];
 #pragma unroll
 for(int c=0;c<C;++c) {int m=bx*AMV_QMT+(AMV_CHANNEL_LAYOUT?lane*C+c:lane+32*c);acc[c]=(m<M && Bias && (AMV_SPLIT_K==1 || blockIdx.z==0))?Bias[m]:0;}
 const int per=(B+AMV_SPLIT_K-1)/AMV_SPLIT_K,first=AMV_SPLIT_K==1?0:blockIdx.z*per,last=min(B,first+per);
 for(int b=first;b<last;++b) {
   #if AMV_STAGE_CODES
   // Adjacent lanes stage adjacent packed bytes. Shared reads then break the
   // long global-code -> dependent-LUT-load chain in the accumulation loop.
   unsigned char* codes=reinterpret_cast<unsigned char*>(L+AMV_QWARPS*TG*H);
   for(int i=threadIdx.x;i<Fixed*TG*AMV_QMT;i+=THREADS) {
     int m=bx*AMV_QMT+i%AMV_QMT,t=(i/AMV_QMT)%TG,e=i/(AMV_QMT*TG);
     codes[i]=(m<M && b*TG+t<T)?P[(e*T+b*TG+t)*M+m]:0;
   }
   #endif
   #if AMV_SHUFFLE_BUILD
   // Each lane loads one pair once, then broadcasts to its own warp's LUT.
   // All lanes participate, including padded tokens and incomplete K groups.
   float xs=0;
   for(int pair0=0;pair0<AMV_QGROUP/2;pair0+=32) {
     int k=b*AMV_QGROUP+2*(pair0+lane);
     float x0=(n<N && k<K && 2*(pair0+lane)<AMV_QGROUP)?X[k*N+n]:0;
     float x1=(n<N && k+1<K && 2*(pair0+lane)+1<AMV_QGROUP)?X[(k+1)*N+n]:0;
     xs+=x0+x1;
     #pragma unroll 1
     for(int j=0;j<16;++j) {
       int src=j*2+lane/16,pair=pair0+src,idx=lane%16;
       float a=__shfl_sync(0xffffffff,x0,src),b1=__shfl_sync(0xffffffff,x1,src);
       if(2*pair<AMV_QGROUP)L[wn*TG*H+pair*16+idx]=float(idx&3)*a+float(idx>>2)*b1;
     }
   }
   #else
   #if AMV_WARP_PRIVATE
   for(int i=wn*TG*H+lane;i<(wn+1)*TG*H;i+=32) {
   #else
   for(int i=threadIdx.x;i<AMV_QWARPS*TG*H;i+=THREADS) {
   #endif
     int ln=i/(TG*H),t=(i/H)%TG,h=i%H,idx=h%16,j=(h/16)*2;
     int tn=by*AMV_QWARPS+ln,k=b*AMV_QGROUP+t*AMV_G+j;
     float x0=(tn<N && k<K)?X[k*N+tn]:0;
     float x1=(tn<N && k+1<K)?X[(k+1)*N+tn]:0;
     L[i]=float(idx&3)*x0+float(idx>>2)*x1;
   }
   float xs=0;
   // One parallel reduction per token, reused by all slices and channels.
   for(int j=lane;j<AMV_QGROUP;j+=32)if(n<N && b*AMV_QGROUP+j<K)xs+=X[(b*AMV_QGROUP+j)*N+n];
   #endif
   #pragma unroll
   for(int d=16;d>0;d/=2)xs+=__shfl_down_sync(0xffffffff,xs,d);
   xs=__shfl_sync(0xffffffff,xs,0);
   #if AMV_WARP_PRIVATE
   // Producer and all consumers are confined to this warp's disjoint table.
   __syncwarp(0xffffffff);
   #else
   __syncthreads();
   #endif
   for(int e=0;e<Fixed;++e) {
   if(mask_bits&(1u<<e)) {
     float raw[C]={};
     #if AMV_LOOKAHEAD
     unsigned ahead[C];
     #pragma unroll
     for(int c=0;c<C;++c) {int m=bx*AMV_QMT+lane+32*c;ahead[c]=m<M?P[(e*T+b*TG)*M+m]:0;}
     #endif
     #if AMV_CODE_BATCH>1
     for(int start=0;start<TG;start+=AMV_CODE_BATCH) {
       unsigned batch[AMV_CODE_BATCH][C];
       #pragma unroll
       for(int j=0;j<AMV_CODE_BATCH;++j) {
         #if AMV_CHANNEL_LAYOUT==2
         #pragma unroll
         for(int c=0;c<C;c+=4) {
           int m=bx*AMV_QMT+lane*C+c,t=start+j;
           if(M%4==0 && m+3<M && t<TG && b*TG+t<T) {
             unsigned word=*reinterpret_cast<const unsigned*>(P+(e*T+b*TG+t)*M+m);
             #pragma unroll
             for(int z=0;z<4;++z)batch[j][c+z]=(word>>(8*z))&255;
           } else {
             #pragma unroll
             for(int z=0;z<4;++z)batch[j][c+z]=(m+z<M && t<TG && b*TG+t<T)?P[(e*T+b*TG+t)*M+m+z]:0;
           }
         }
         #else
         #pragma unroll
         for(int c=0;c<C;++c) {
           int m=bx*AMV_QMT+lane+32*c,t=start+j;
           batch[j][c]=(m<M && t<TG && b*TG+t<T)?amv_load_code(P+(e*T+b*TG+t)*M+m):0;
         }
         #endif
       }
       #pragma unroll
       for(int j=0;j<AMV_CODE_BATCH;++j) {
         #pragma unroll
         for(int c=0;c<C;++c) {
           int t=start+j;
           if(t<TG && b*TG+t<T) {
             unsigned code=batch[j][c];float v=L[(wn*TG+t)*H+(code&15)];
             #if AMV_G==4
             v+=L[(wn*TG+t)*H+16+(code>>4)];
             #endif
             raw[c]+=v;
           }
         }
       }
     }
     #else
     #if AMV_QUNROLL==32
     #pragma unroll 32
     #elif AMV_QUNROLL==8
     #pragma unroll 8
     #elif AMV_QUNROLL==4
     #pragma unroll 4
     #else
     #pragma unroll 1
     #endif
     for(int t=0;t<TG;++t)if(b*TG+t<T) {
       #if AMV_LOOKAHEAD
       unsigned next[C];
       #pragma unroll
       for(int c=0;c<C;++c) {
         int m=bx*AMV_QMT+lane+32*c;
         next[c]=(m<M && t+1<TG && b*TG+t+1<T)?P[(e*T+b*TG+t+1)*M+m]:0;
       }
       #endif
       #if AMV_CHANNEL_LAYOUT==2 && AMV_STAGE_CODES==0
       unsigned decoded[C];
       #pragma unroll
       for(int c0=0;c0<C;c0+=4) {
         int m0=bx*AMV_QMT+lane*C+c0;
         if(M%4==0 && m0+3<M) {
           unsigned packed=*reinterpret_cast<const unsigned*>(P+(e*T+b*TG+t)*M+m0);
           #pragma unroll
           for(int j=0;j<4;++j)decoded[c0+j]=(packed>>(8*j))&255;
         } else {
           #pragma unroll
           for(int j=0;j<4;++j)decoded[c0+j]=m0+j<M?P[(e*T+b*TG+t)*M+m0+j]:0;
         }
       }
       #endif
       #pragma unroll
       for(int c=0;c<C;++c) {
         int off=AMV_CHANNEL_LAYOUT?lane*C+c:lane+32*c,m=bx*AMV_QMT+off;
         if(m<M) {
           #if AMV_LOOKAHEAD
           unsigned code=ahead[c];
           #elif AMV_STAGE_CODES
           unsigned code=codes[(e*TG+t)*AMV_QMT+off];
           #elif AMV_CHANNEL_LAYOUT==2
           unsigned code=decoded[c];
           #else
           unsigned code=amv_load_code(P+(e*T+b*TG+t)*M+m);
           #endif
           float v=L[(wn*TG+t)*H+(code&15)];
           #if AMV_G==4
           v+=L[(wn*TG+t)*H+16+(code>>4)];
           #endif
           raw[c]+=v;
         }
       }
       #if AMV_LOOKAHEAD
       #pragma unroll
       for(int c=0;c<C;++c)ahead[c]=next[c];
       #endif
     }
     #endif
     #pragma unroll
     for(int c=0;c<C;++c) {
       int m=bx*AMV_QMT+(AMV_CHANNEL_LAYOUT?lane*C+c:lane+32*c);
       if(m<M) {int idx=AMV_META_LAYOUT?(e*B+b)*M+m:(e*M+m)*B+b;acc[c]+=S[idx]*raw[c]+A[idx]*xs;}
     }
   }
   #if AMV_SLICE_SYNC
   __syncthreads();
   #endif
   }
   #if AMV_WARP_PRIVATE
   __syncwarp(0xffffffff);
   #else
   __syncthreads();
   #endif
 }
 #pragma unroll
 for(int c=0;c<C;++c) {int m=bx*AMV_QMT+(AMV_CHANNEL_LAYOUT?lane*C+c:lane+32*c);if(n<N && m<M)Y[((AMV_SPLIT_K==1?0:blockIdx.z)*N+n)*M+m]=acc[c];}
 if(Counts && threadIdx.x==0)Counts[(blockIdx.z*gridDim.y+by)*gridDim.x+bx]=max(0,min(T,last*TG)-first*TG);
}

// Deterministic FP32 split-K reduction; each output has exactly one writer.
#ifndef AMV_REDUCE_PARTIALS_DEFINED
#define AMV_REDUCE_PARTIALS_DEFINED
extern "C" __global__ void amv_reduce_partials(const float* P,float* Y,int size,int splits) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<size) {float v=0;for(int s=0;s<splits;++s)v+=P[s*size+i];Y[i]=v;}
}
#endif
