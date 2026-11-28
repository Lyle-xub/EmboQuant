// P3 Register-Nibble: real subset-sum tables in lane registers.
// Four SHFL lookups per 8 K / slice / output, versus two shared LDS in Binary8.
// All lanes participate, including padded token/channel lanes.
extern "C" __global__ void amv_v2_main(const float* X,const unsigned short* P,
 const float* S,const float* A,const float* Bias,const int* Depth,float* Y,int N,int M,int K){
 constexpr int C=MT/32,R=RT;
 int lane=threadIdx.x%32,w=threadIdx.x/32,n0=(blockIdx.y*WARPS+w)*R;
 int B=(K+127)/128,T=(K+7)/8,first=B*blockIdx.z/gridDim.z,last=B*(blockIdx.z+1)/gridDim.z,depth=Depth[0];
 float acc[R][C];
 #pragma unroll
 for(int r=0;r<R;++r){
  #pragma unroll
  for(int c=0;c<C;++c){int m=blockIdx.x*MT+(MAP?lane+32*c:lane*C+c);acc[r][c]=m<M&&Bias&&blockIdx.z==0?Bias[m]:0;}
 }
 for(int b=first;b<last;++b){
  float raw[OFFICIAL?1:4][R][C]={},xs[R]={};
  for(int j=0;j<16;++j){int t=b*16+j;float lo[R]={},hi[R]={};
   #pragma unroll
   for(int r=0;r<R;++r){
    float v=lane<8&&n0+r<N&&t*8+lane<K?X[ROW?(n0+r)*K+t*8+lane:(t*8+lane)*N+n0+r]:0;
    #pragma unroll
    for(int z=0;z<4;++z){float a=__shfl_sync(0xffffffff,v,z),h=__shfl_sync(0xffffffff,v,z+4);lo[r]+=float((lane>>z)&1)*a;hi[r]+=float((lane>>z)&1)*h;xs[r]+=a+h;}
   }
   #pragma unroll
   for(int e=0;e<4;++e)if(e<depth){
    unsigned codes[C];
    #pragma unroll
    for(int c=0;c<C;c+=2){int m=blockIdx.x*MT+(MAP?lane+32*c:lane*C+c);
     if(C>=2&&!MAP&&M%2==0&&m+1<M&&t<T){unsigned v=*reinterpret_cast<const unsigned*>(P+(e*T+t)*M+m);codes[c]=v&65535;if(c+1<C)codes[c+1]=v>>16;}
     else{codes[c]=m<M&&t<T?P[(e*T+t)*M+m]:0;if(c+1<C)codes[c+1]=m+(MAP?32:1)<M&&t<T?P[(e*T+t)*M+m+(MAP?32:1)]:0;}
    }
    #pragma unroll
    for(int c=0;c<C;++c){unsigned code=codes[c];
     #pragma unroll
     for(int r=0;r<R;++r){
      float a=__shfl_sync(0xffffffff,lo[r],code&15)+__shfl_sync(0xffffffff,hi[r],(code>>4)&15);
      float h=__shfl_sync(0xffffffff,lo[r],(code>>8)&15)+__shfl_sync(0xffffffff,hi[r],code>>12);
      raw[OFFICIAL?0:e][r][c]+=(a+2*h)*(OFFICIAL?(e==0?1.0f:e==1?.25f:e==2?.0625f:.015625f):1.0f);
     }
    }
   }
  }
  #pragma unroll
  for(int c=0;c<C;++c){int m=blockIdx.x*MT+(MAP?lane+32*c:lane*C+c);if(m<M){
   #if OFFICIAL
   float scale=S[b*M+m];
   #if GAMMA
   float gamma=A[((depth-1)*B+b)*M+m];
   #else
   float gamma=.5f-A[b*M+m];if(depth>1)gamma-=.375f;if(depth>2)gamma-=.09375f;if(depth>3)gamma-=.0234375f;
   #endif
   #pragma unroll
   for(int r=0;r<R;++r)acc[r][c]+=scale*(raw[0][r][c]+gamma*xs[r]);
   #else
   #pragma unroll
   for(int e=0;e<4;++e)if(e<depth){float scale=S[(e*B+b)*M+m],offset=A[(e*B+b)*M+m];
    #pragma unroll
    for(int r=0;r<R;++r)acc[r][c]+=scale*raw[e][r][c]+offset*xs[r];}
   #endif
  }}
 }
 #pragma unroll
 for(int r=0;r<R;++r){
  #pragma unroll
  for(int c=0;c<C;++c){int m=blockIdx.x*MT+(MAP?lane+32*c:lane*C+c);if(n0+r<N&&m<M)Y[(blockIdx.z*N+n0+r)*M+m]=acc[r][c];}
 }
}
