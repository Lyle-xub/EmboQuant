// Diagnostic-only equal-output-work kernels. Timings are NOT additive stages.
extern "C" __global__ void amv_v2_micro(const float* X,const unsigned short* P,float* Y,
 int N,int M,int K,int Depth){
 const int lane=threadIdx.x%32,w=threadIdx.x/32,n=blockIdx.y*4+w,T=(K+7)/8;
 extern __shared__ float tables[];float* L=tables+w*256;
 float acc[4]={};
 for(int t=0;t<T;++t){
  #if MODE!=1
  float v=lane<8&&n<N&&t*8+lane<K?X[ROW?n*K+t*8+lane:(t*8+lane)*N+n]:0;
  float x[8];
  #pragma unroll
  for(int j=0;j<8;++j)x[j]=__shfl_sync(0xffffffff,v,j);
  #if MODE==3
  float lo=0,hi=0;
  #pragma unroll
  for(int j=0;j<4;++j){lo+=float((lane>>j)&1)*x[j];hi+=float((lane>>j)&1)*x[4+j];}
  #elif DP
  if(lane==0)L[0]=0;__syncwarp();
  #pragma unroll
  for(int j=0;j<8;++j){for(int i=lane;i<(1<<j);i+=32)L[i+(1<<j)]=L[i]+x[j];__syncwarp();}
  #else
  #pragma unroll
  for(int ix=lane;ix<256;ix+=32){float v0=0;
   #pragma unroll
   for(int j=0;j<8;++j)v0+=float((ix>>j)&1)*x[j];L[ix]=v0;}
  __syncwarp();
  #endif
  #endif
  #if MODE==0
  #pragma unroll
  for(int c=0;c<4;++c)acc[c]+=L[lane+32*c];
  #else
  for(int e=0;e<Depth;++e){
   #pragma unroll
   for(int c=0;c<4;++c){int m=blockIdx.x*128+lane*4+c;
    unsigned code=m<M?P[(e*T+t)*M+m]:0;
    #if MODE==1
    acc[c]+=float(code&255)+2*float(code>>8);
    #elif MODE==3
    float a=__shfl_sync(0xffffffff,lo,code&15)+__shfl_sync(0xffffffff,hi,(code>>4)&15);
    float h=__shfl_sync(0xffffffff,lo,(code>>8)&15)+__shfl_sync(0xffffffff,hi,code>>12);
    acc[c]+=a+2*h;
    #else
    acc[c]+=L[code&255]+2*L[code>>8];
    #endif
   }
  }
  #endif
  #if MODE!=1 && MODE!=3
  __syncwarp();
  #endif
 }
 #pragma unroll
 for(int c=0;c<4;++c){int m=blockIdx.x*128+lane*4+c;if(n<N&&m<M)Y[n*M+m]=acc[c];}
}
