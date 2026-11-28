// Build the exact two-digit halves once for the entire layer, then reuse them
// across output CTAs and slices. Temporary memory is bounded by the Python API.
#ifndef AMV_G
#define AMV_G 4
#endif
#ifndef AMV_GF_MT
#define AMV_GF_MT 16
#endif
#ifndef AMV_GF_WARPS
#define AMV_GF_WARPS 4
#endif
#ifndef AMV_GF_UNROLL
#define AMV_GF_UNROLL 4
#endif
#ifndef AMV_GF_QGROUP
#define AMV_GF_QGROUP 128
#endif
extern "C" __global__ void amv_factor_build(const float* X,float* L,int N,int K) {
 constexpr int H=AMV_G==4?32:16;
 int T=(K+AMV_G-1)/AMV_G;
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<T*H*N;i+=gridDim.x*blockDim.x) {
   int n=i%N,h=(i/N)%H,t=i/(N*H),idx=h%16,k=t*AMV_G+(h/16)*2;
   float x0=k<K?X[k*N+n]:0,x1=k+1<K?X[(k+1)*N+n]:0;
   L[i]=float(idx&3)*x0+float(idx>>2)*x1;
 }
}
extern "C" __global__ void amv_factor_lookup(
 const float* __restrict__ X,const unsigned char* __restrict__ P,
 const float* __restrict__ S,const float* __restrict__ A,
 const float* __restrict__ Bias,const unsigned char* __restrict__ Mask,
 float* __restrict__ Y,const float* __restrict__ L,
 int N,int M,int K,int E,int QG,int Fixed) {
 constexpr int H=AMV_G==4?32:16,C=AMV_GF_MT/AMV_GF_WARPS,TG=AMV_GF_QGROUP/AMV_G;
 int n=blockIdx.y*32+threadIdx.x%32,owner=threadIdx.x/32;
 if(n>=N)return;
 int T=(K+AMV_G-1)/AMV_G,B=(K+AMV_GF_QGROUP-1)/AMV_GF_QGROUP;
 unsigned mask_bits=0;
 #pragma unroll
 for(int e=0;e<4;++e)if(e<Fixed && (!Mask || Mask[n*E+e]))mask_bits|=1u<<e;
 float acc[C];
 #pragma unroll
 for(int c=0;c<C;++c) {int m=blockIdx.x*AMV_GF_MT+owner+c*AMV_GF_WARPS;acc[c]=(m<M && Bias)?Bias[m]:0;}
 for(int b=0;b<B;++b) {
   float xs=0;
   for(int k=b*AMV_GF_QGROUP;k<(b+1)*AMV_GF_QGROUP && k<K;++k)xs+=X[k*N+n];
   for(int e=0;e<Fixed;++e)if(mask_bits&(1u<<e)) {
     float raw[C]={};
     #if AMV_GF_UNROLL==8
     #pragma unroll 8
     #elif AMV_GF_UNROLL==4
     #pragma unroll 4
     #else
     #pragma unroll 1
     #endif
     for(int j=0;j<TG;++j)if(b*TG+j<T) {
       int t=b*TG+j;
       #pragma unroll
       for(int c=0;c<C;++c) {
         int m=blockIdx.x*AMV_GF_MT+owner+c*AMV_GF_WARPS;
         if(m<M) {
           unsigned code=P[(e*T+t)*M+m];
           float v=L[(t*H+(code&15))*N+n];
           #if AMV_G==4
           v+=L[(t*H+16+(code>>4))*N+n];
           #endif
           raw[c]+=v;
         }
       }
     }
     #pragma unroll
     for(int c=0;c<C;++c) {
       int m=blockIdx.x*AMV_GF_MT+owner+c*AMV_GF_WARPS;
       if(m<M) {int i=(e*M+m)*B+b;acc[c]+=S[i]*raw[c]+A[i]*xs;}
     }
   }
 }
 #pragma unroll
 for(int c=0;c<C;++c) {int m=blockIdx.x*AMV_GF_MT+owner+c*AMV_GF_WARPS;if(m<M)Y[n*M+m]=acc[c];}
}
