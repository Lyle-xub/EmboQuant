// P2: explicit verified official s0/z0 only. One folded FP32 raw accumulator.
__device__ __forceinline__ int lut_index(int w,int ix,int r){return LSPLIT?(w*RT+r)*256+ix:(w*256+ix)*RT+r;}
extern "C" __global__ void amv_v2_main(
 const float* X,const unsigned short* P,const float* S,const float* A,
 const float* Bias,const int* Depth,float* Y,int N,int M,int K){
 constexpr int C=MT/32,R=RT;
 extern __shared__ float L[];
 int lane=threadIdx.x%32,w=threadIdx.x/32,n0=(blockIdx.y*WARPS+w)*R;
 int B=(K+127)/128,T=(K+7)/8,first=B*blockIdx.z/gridDim.z,last=B*(blockIdx.z+1)/gridDim.z;
 int depth=Depth[0];
 float acc[R][C];
 #pragma unroll
 for(int r=0;r<R;++r){
  #pragma unroll
  for(int c=0;c<C;++c){int m=blockIdx.x*MT+(MAP?lane+32*c:lane*C+c);acc[r][c]=m<M&&Bias&&blockIdx.z==0?Bias[m]:0;}
 }
 for(int b=first;b<last;++b){
  float raw[R][C]={},xs[R]={};
  for(int start=0;start<16;start+=PF){
   #if !INLINE
   unsigned codes[PF][4][C];
   #endif
   #if HOIST
   #pragma unroll
   for(int j=0;j<PF;++j){int t=b*16+start+j;
    #pragma unroll
    for(int e=0;e<4;++e)if(e<depth){
     #pragma unroll
     for(int c=0;c<C;c+=2){int m=blockIdx.x*MT+(MAP?lane+32*c:lane*C+c);
      if(C>=2&&!MAP&&M%2==0&&m+1<M&&t<T){unsigned word=*reinterpret_cast<const unsigned*>(P+(e*T+t)*M+m);codes[j][e][c]=word&65535;if(c+1<C)codes[j][e][c+1]=word>>16;}
      else{codes[j][e][c]=m<M&&t<T?P[(e*T+t)*M+m]:0;if(c+1<C)codes[j][e][c+1]=m+(MAP?32:1)<M&&t<T?P[(e*T+t)*M+m+(MAP?32:1)]:0;}
     }
    }
   }
   #endif
   #pragma unroll
   for(int j=0;j<PF;++j){int t=b*16+start+j;
    #pragma unroll
    for(int r=0;r<R;++r){
     float v=lane<8&&n0+r<N&&t*8+lane<K?X[ROW?(n0+r)*K+t*8+lane:(t*8+lane)*N+n0+r]:0;
     float x[8];
     #pragma unroll
     for(int d=0;d<8;++d){x[d]=__shfl_sync(0xffffffff,v,d);xs[r]+=x[d];}
     #if BUILD
     float lo=0,hi=0;
     #pragma unroll
     for(int d=0;d<4;++d){lo+=float((lane>>d)&1)*x[d];hi+=float((lane>>d)&1)*x[4+d];}
     #pragma unroll
     for(int i=0;i<8;++i){int idx=lane+32*i;L[lut_index(w,idx,r)]=lo+__shfl_sync(0xffffffff,hi,idx>>4);}
     #else
     #pragma unroll
     for(int idx=lane;idx<256;idx+=32){float value=0;
      #pragma unroll
      for(int d=0;d<8;++d)value+=float((idx>>d)&1)*x[d];L[lut_index(w,idx,r)]=value;}
     #endif
    }
    __syncwarp();
    #if !HOIST && !INLINE
    #pragma unroll
    for(int e=0;e<4;++e)if(e<depth){
     #pragma unroll
     for(int c=0;c<C;c+=2){int m=blockIdx.x*MT+(MAP?lane+32*c:lane*C+c);
      if(C>=2&&!MAP&&M%2==0&&m+1<M&&t<T){unsigned word=*reinterpret_cast<const unsigned*>(P+(e*T+t)*M+m);codes[j][e][c]=word&65535;if(c+1<C)codes[j][e][c+1]=word>>16;}
      else{codes[j][e][c]=m<M&&t<T?P[(e*T+t)*M+m]:0;if(c+1<C)codes[j][e][c+1]=m+(MAP?32:1)<M&&t<T?P[(e*T+t)*M+m+(MAP?32:1)]:0;}
     }
    }
    #endif
    #pragma unroll
    for(int e=0;e<4;++e)if(e<depth){
     #if INLINE
     unsigned live[C];
     #pragma unroll
     for(int c=0;c<C;c+=2){int m=blockIdx.x*MT+(MAP?lane+32*c:lane*C+c);
      if(C>=2&&!MAP&&M%2==0&&m+1<M&&t<T){unsigned word=*reinterpret_cast<const unsigned*>(P+(e*T+t)*M+m);live[c]=word&65535;if(c+1<C)live[c+1]=word>>16;}
      else{live[c]=m<M&&t<T?P[(e*T+t)*M+m]:0;if(c+1<C)live[c+1]=m+(MAP?32:1)<M&&t<T?P[(e*T+t)*M+m+(MAP?32:1)]:0;}
     }
     #endif
     #pragma unroll
     for(int c=0;c<C;++c){
      #if INLINE
      unsigned code=live[c];
      #else
      unsigned code=codes[j][e][c];
      #endif
      #pragma unroll
      for(int r=0;r<R;++r)raw[r][c]+=(L[lut_index(w,code&255,r)]+2.0f*L[lut_index(w,code>>8,r)])*(e==0?1.0f:e==1?0.25f:e==2?0.0625f:0.015625f);
     }
    }
    __syncwarp();
   }
  }
  #pragma unroll
  for(int c=0;c<C;++c){int m=blockIdx.x*MT+(MAP?lane+32*c:lane*C+c);if(m<M){
   float scale=S[b*M+m];
   #if GAMMA
   float gamma=A[((depth-1)*B+b)*M+m];
   #else
   float gamma=.5f-A[b*M+m];
   if(depth>1)gamma-=.375f;
   if(depth>2)gamma-=.09375f;
   if(depth>3)gamma-=.0234375f;
   #endif
   #pragma unroll
   for(int r=0;r<R;++r)acc[r][c]+=scale*(raw[r][c]+gamma*xs[r]);
  }}
 }
 #pragma unroll
 for(int r=0;r<R;++r){
  #pragma unroll
  for(int c=0;c<C;++c){int m=blockIdx.x*MT+(MAP?lane+32*c:lane*C+c);if(n0+r<N&&m<M)Y[(blockIdx.z*N+n0+r)*M+m]=acc[r][c];}
 }
}
