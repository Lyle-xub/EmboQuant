// FP32 baseline: one output/thread; no lookup table. Same packed E,T,M bytes.
#ifndef AMV_G
#define AMV_G 4
#endif
#ifndef AMV_META_LAYOUT
#define AMV_META_LAYOUT 0
#endif

#if AMV_DIRECT_GATE_UP
__device__ __forceinline__ float amv_direct_round_bf16(float x) {
 const unsigned bits=__float_as_uint(x);
 return __uint_as_float((bits+0x7fffu+((bits>>16)&1u))&0xffff0000u);
}

__device__ __forceinline__ float amv_direct_gate_up_product(float gate,float up) {
 #if AMV_DIRECT_GATE_UP_BF16
 gate=amv_direct_round_bf16(gate);
 up=amv_direct_round_bf16(up);
 #endif
 const float z=.7978845608028654f*(gate+.044715f*gate*gate*gate);
 float t;
 asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(z));
 const float a=.5f*gate*(1.0f+t);
 #if AMV_DIRECT_GATE_UP_BF16
 return amv_direct_round_bf16(amv_direct_round_bf16(a)*up);
 #else
 return a*up;
 #endif
}
#endif

extern "C" __global__ void amv_direct(
 const float* X, const unsigned char* P, const float* S, const float* A,
 const float* Bias, const unsigned char* Mask, float* Y,
 int N,int M,int K,int E,int QG,int Fixed) {
 const int z=blockIdx.x*blockDim.x+threadIdx.x, n=z%N,m=z/N;
 if(m>=M) return;
 const int T=(K+AMV_G-1)/AMV_G,B=(K+QG-1)/QG;
 float y=Bias?Bias[m]:0;
 for(int b=0;b<B;++b) {
   float xs=0;
   for(int k=b*QG;k<(b+1)*QG && k<K;++k) xs+=X[k*N+n];
   for(int e=0;e<Fixed;++e) if(!Mask || Mask[n*E+e]) {
     float raw=0;
     for(int t=b*QG/AMV_G;t<(b+1)*QG/AMV_G && t<T;++t) {
       unsigned int code=P[(e*T+t)*M+m];
       float v=0;
       #pragma unroll
       for(int j=0;j<AMV_G;++j) {
         int k=t*AMV_G+j;
         if(k<K) v+=float((code>>(2*j))&3)*X[k*N+n];
       }
       raw+=v;
     }
     int i=AMV_META_LAYOUT?(e*B+b)*M+m:(e*M+m)*B+b;
     y+=S[i]*raw+A[i]*xs;
   }
 }
 Y[n*M+m]=y;
}

// Tiled direct: lanes are output channels; stage four tokens of one QG.
// All block barriers are unconditional, including N/M tails.
#if AMV_DIRECT_GATE_UP
extern "C" __global__ void amv_direct_gate_up_tiled(
#else
extern "C" __global__ void amv_direct_tiled(
#endif
 const float* X,const unsigned char* P,const float* S,const float* A,
 const float* Bias,const unsigned char* Mask,float* Y,
 int N,int M,int K,int E,int QG,int Fixed) {
 extern __shared__ float tile[];
 int ln=threadIdx.x/32,lm=threadIdx.x%32;
 int n=blockIdx.y*4+ln,m=blockIdx.x*32+lm;
 int T=(K+AMV_G-1)/AMV_G,B=(K+QG-1)/QG;
 float y=(m<M && Bias)?Bias[m]:0;
 for(int b=0;b<B;++b) {
   for(int i=threadIdx.x;i<4*QG;i+=128) {
     int tn=blockIdx.y*4+i/QG,k=b*QG+i%QG;
     tile[i]=(tn<N && k<K)?X[k*N+tn]:0;
   }
   __syncthreads();
   if(n<N && m<M) {
     float xs=0;
     for(int j=0;j<QG && b*QG+j<K;++j) xs+=tile[ln*QG+j];
     for(int e=0;e<Fixed;++e) if(!Mask || Mask[n*E+e]) {
       float raw=0;
       for(int t=b*QG/AMV_G;t<(b+1)*QG/AMV_G && t<T;++t) {
         unsigned int code=P[(e*T+t)*M+m]; float v=0;
         #pragma unroll
         for(int j=0;j<AMV_G;++j)
           v+=float((code>>(2*j))&3)*tile[ln*QG+t*AMV_G-b*QG+j];
         raw+=v;
       }
       int i=AMV_META_LAYOUT?(e*B+b)*M+m:(e*M+m)*B+b;
       y+=S[i]*raw+A[i]*xs;
     }
   }
   __syncthreads();
 }
 #if AMV_DIRECT_GATE_UP
 // Each adjacent pair of lanes holds one Gate and Up. Tails still shuffle.
 const float up=__shfl_xor_sync(0xffffffff,y,1);
 if(n<N && m<M && !(lm&1)) Y[n*(M/2)+m/2]=amv_direct_gate_up_product(y,up);
 #else
 if(n<N && m<M) Y[n*M+m]=y;
 #endif
}
