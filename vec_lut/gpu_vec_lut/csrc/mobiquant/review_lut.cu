// Experimental coalesced m-lane kernel. QG remains 128; t-word32 is an
// explicitly different offline layout. Each warp owns its factorized LUT.
#if AMV_GATE_UP
__device__ __forceinline__ float amv_gate_up_round_bf16(float x) {
 unsigned u=__float_as_uint(x);
 return __uint_as_float((u+0x7fffu+((u>>16)&1u))&0xffff0000u);
}

// Preserve the model's separate BF16 Gate, Up, GELU and product boundaries.
__device__ __forceinline__ float amv_gate_up_product(float gate,float up) {
 #if AMV_GATE_UP_BF16
 gate=amv_gate_up_round_bf16(gate);up=amv_gate_up_round_bf16(up);
 #endif
 float z=.7978845608028654f*(gate+.044715f*gate*gate*gate),t;
 asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(z));
 float a=.5f*gate*(1.0f+t);
 #if AMV_GATE_UP_BF16
 return amv_gate_up_round_bf16(amv_gate_up_round_bf16(a)*up);
 #else
 return a*up;
 #endif
}
#endif

extern "C" __global__ void amv_review_lut(
 const float* X,const unsigned char* P,const float* S,const float* A,
 const float* Bias,const unsigned char* Mask,float* Y,
 int N,int M,int K,int E,int Fixed) {
 constexpr int TG=128/AMV_G,H=AMV_G==4?32:16,C=AMV_MT/32;
 extern __shared__ float L[];
 int lane=threadIdx.x%32,w=threadIdx.x/32,n=blockIdx.y*AMV_WARPS+w;
 int B=(K+127)/128,T=(K+AMV_G-1)/AMV_G,TW=(T+3)/4;
 int first=B*blockIdx.z/gridDim.z,last=B*(blockIdx.z+1)/gridDim.z;
 unsigned bits=0;for(int e=0;e<Fixed;++e)if(n<N&&(!Mask||Mask[n*E+e]))bits|=1u<<e;
 float acc[C];
 #pragma unroll
 for(int c=0;c<C;++c){int m=blockIdx.x*AMV_MT+lane+c*32;acc[c]=(m<M&&Bias&&blockIdx.z==0)?Bias[m]:0;}
 for(int b=first;b<last;++b){
   for(int i=lane;i<TG*H;i+=32){
     int t=i/H,h=i%H,k=b*128+t*AMV_G+(h/16)*2;
     float x0=n<N&&k<K?X[k*N+n]:0,x1=n<N&&k+1<K?X[(k+1)*N+n]:0;
     L[w*TG*H+i]=float(h&3)*x0+float((h%16)>>2)*x1;
   }
   float xs=0;for(int k=lane;k<128;k+=32)if(n<N&&b*128+k<K)xs+=X[(b*128+k)*N+n];
   #pragma unroll
   for(int d=16;d>0;d/=2)xs+=__shfl_down_sync(0xffffffff,xs,d);
   xs=__shfl_sync(0xffffffff,xs,0);__syncwarp();
   float weighted[C]={};float beta=0;
   #pragma unroll
   for(int e=0;e<4;++e)if(bits&(1u<<e)){
     float raw[C]={};
     for(int start=0;start<TG;start+=4){
       unsigned codes[4][C];
       #pragma unroll
       for(int c=0;c<C;++c){
         int m=blockIdx.x*AMV_MT+lane+c*32,t=b*TG+start;
         #if AMV_WORD32
         unsigned word=m<M&&t<T?reinterpret_cast<const unsigned*>(P)[(e*TW+t/4)*M+m]:0;
         #pragma unroll
         for(int j=0;j<4;++j)codes[j][c]=(word>>(8*j))&255;
         #else
         #pragma unroll
         for(int j=0;j<4;++j)codes[j][c]=m<M&&t+j<T?P[(e*T+t+j)*M+m]:0;
         #endif
       }
       #pragma unroll
       for(int j=0;j<4;++j)if(b*TG+start+j<T){
         #pragma unroll
         for(int c=0;c<C;++c){unsigned ix=codes[j][c];float v=L[w*TG*H+(start+j)*H+(ix&15)];
           #if AMV_G==4
           v+=L[w*TG*H+(start+j)*H+16+(ix>>4)];
           #endif
           raw[c]+=v;
         }
       }
     }
     #pragma unroll
     for(int c=0;c<C;++c){int m=blockIdx.x*AMV_MT+lane+c*32;if(m<M){
       #if AMV_STRUCTURED
       weighted[c]+=raw[c]*(1.0f/float(1<<(2*e)));
       #else
       acc[c]+=S[(e*B+b)*M+m]*raw[c]+A[(e*B+b)*M+m]*xs;
       #endif
     }}
     if(e)beta+=-1.5f/float(1<<(2*e));
   }
   #if AMV_STRUCTURED
   #pragma unroll
   for(int c=0;c<C;++c){int m=blockIdx.x*AMV_MT+lane+c*32;if(m<M)acc[c]+=S[b*M+m]*(weighted[c]+(.5f-A[b*M+m]+beta)*xs);}
   #endif
   __syncwarp();
 }
 #pragma unroll
 for(int c=0;c<C;++c){
   int m=blockIdx.x*AMV_MT+lane+c*32;
   #if AMV_GATE_UP
   // Adjacent lanes hold one interleaved Gate/Up pair. All lanes participate
   // in the shuffle, including token and output tails.
   float up=__shfl_xor_sync(0xffffffff,acc[c],1);
   if(n<N&&m<M&&!(lane&1))Y[n*(M/2)+m/2]=amv_gate_up_product(acc[c],up);
   #else
   if(n<N&&m<M)Y[(blockIdx.z*N+n)*M+m]=acc[c];
   #endif
 }
}
extern "C" __global__ void amv_review_reduce(const float* P,float* Y,int size,int splits){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<size){float v=0;for(int s=0;s<splits;++s)v+=P[s*size+i];Y[i]=v;}
}

#if AMV_GATE_UP
extern "C" __global__ void amv_review_gate_up_reduce(const float* P,float* H,int size,int splits){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=size)return;
 float gate=0,up=0;
 for(int s=0;s<splits;++s){int j=2*(s*size+i);gate+=P[j];up+=P[j+1];}
 H[i]=amv_gate_up_product(gate,up);
}
#endif
