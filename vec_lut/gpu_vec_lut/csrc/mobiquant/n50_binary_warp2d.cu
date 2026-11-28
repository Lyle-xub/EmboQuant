// P5 Hybrid: warp = NT token lanes x (32/NT) channel lanes.
// CTA warps share [K tile, 256 subset entries, token] tables; real lookup only.
__device__ __forceinline__ int code_index(int e,int t,int m,int T,int M){
 #if LAYOUT==0
 return (e*T+t)*M+m;
 #elif LAYOUT==1
 return (e*M+m)*((T+TI-1)/TI*TI)+t;
 #elif LAYOUT==2
 return ((((e*((T+TI-1)/TI)+t/TI)*((M+MI-1)/MI)+m/MI)*MI+m%MI)*TI+t%TI);
 #else
 return ((((e*((T+TI-1)/TI)+t/TI)*((M+MI-1)/MI)+m/MI)*TI+t%TI)*MI+m%MI);
 #endif
}
extern "C" __global__ void amv_v2_main(const float* X,const unsigned short* P,
 const float* S,const float* A,const float* Bias,const int* Depth,float* Y,int N,int M,int K){
 constexpr int C=MT/32,NM=32/NT,STRIDE=NT+PAD;
 int lane=threadIdx.x%32,w=threadIdx.x/32,ln=lane%NT,lm=lane/NT,n=blockIdx.y*NT+ln;
 int mb=(blockIdx.x*WARPS+w)*NM*C+lm*C;
 int B=(K+127)/128,T=(K+7)/8,first=B*blockIdx.z/gridDim.z,last=B*(blockIdx.z+1)/gridDim.z,depth=Depth[0];
 extern __shared__ float L[];
 float acc[C];
 #pragma unroll
 for(int c=0;c<C;++c)acc[c]=mb+c<M&&Bias&&blockIdx.z==0?Bias[mb+c]:0;
 for(int b=first;b<last;++b){float raw[OFFICIAL?1:4][C]={},xs=0;
  for(int start=0;start<16;start+=KT){
   #pragma unroll
   for(int tile=0;tile<KT;++tile){int t=b*16+start+tile;float x[8];
    #pragma unroll
    for(int j=0;j<8;++j){int k=t*8+j;x[j]=n<N&&k<K?X[ROW?n*K+k:k*N+n]:0;xs+=x[j];}
    for(int idx=threadIdx.x/NT;idx<256;idx+=WARPS*32/NT){float value=0;
     #pragma unroll
     for(int j=0;j<8;++j)value+=float((idx>>j)&1)*x[j];
     L[(tile*256+idx)*STRIDE+ln]=value;
    }
   }
   __syncthreads();
   #pragma unroll
   for(int tile=0;tile<KT;++tile){int t=b*16+start+tile;
    #pragma unroll
    for(int e=0;e<4;++e)if(e<depth){
     unsigned code[C];
     #pragma unroll
     for(int c=0;c<C;c+=2){int m=mb+c;
      unsigned low=0,high=0;
      if(!BCAST||ln==0){
       if(C>=2&&(LAYOUT==0||LAYOUT==3)&&M%2==0&&m+1<M&&t<T){unsigned v=*reinterpret_cast<const unsigned*>(P+code_index(e,t,m,T,M));low=v&65535;high=v>>16;}
       else{low=m<M&&t<T?P[code_index(e,t,m,T,M)]:0;if(c+1<C)high=m+1<M&&t<T?P[code_index(e,t,m+1,T,M)]:0;}
      }
      if(BCAST){low=__shfl_sync(0xffffffff,low,lm*NT);high=__shfl_sync(0xffffffff,high,lm*NT);}
      code[c]=low;if(c+1<C)code[c+1]=high;
     }
     #pragma unroll
     for(int c=0;c<C;++c){unsigned ix=code[c];float a=L[(tile*256+(ix&255))*STRIDE+ln],h=L[(tile*256+(ix>>8))*STRIDE+ln];
      raw[OFFICIAL?0:e][c]+=(a+2*h)*(OFFICIAL?(e==0?1.0f:e==1?.25f:e==2?.0625f:.015625f):1.0f);
     }
    }
   }
   __syncthreads();
  }
  #pragma unroll
  for(int c=0;c<C;++c){int m=mb+c;if(m<M){
   #if OFFICIAL
   float scale=S[b*M+m];
   #if GAMMA
   float gamma=A[((depth-1)*B+b)*M+m];
   #else
   float gamma=.5f-A[b*M+m];if(depth>1)gamma-=.375f;if(depth>2)gamma-=.09375f;if(depth>3)gamma-=.0234375f;
   #endif
   acc[c]+=scale*(raw[0][c]+gamma*xs);
   #else
   #pragma unroll
   for(int e=0;e<4;++e)if(e<depth)acc[c]+=S[(e*B+b)*M+m]*raw[e][c]+A[(e*B+b)*M+m]*xs;
   #endif
  }}
 }
 #pragma unroll
 for(int c=0;c<C;++c)if(n<N&&mb+c<M)Y[(blockIdx.z*N+n)*M+mb+c]=acc[c];
}
