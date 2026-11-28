// FP32 warp-distributed register LUT: lane h holds one half-table entry.
// Every participating lane executes every shuffle, including M-tail lanes.
// All slices of a token share the same table. No CTA shared state or barriers.
#ifndef AMV_G
#define AMV_G 4
#endif
#ifndef AMV_RMT
#define AMV_RMT 128
#endif
#ifndef AMV_RW
#define AMV_RW 4
#endif
#ifndef AMV_RT
#define AMV_RT 1
#endif
#ifndef AMV_RQG
#define AMV_RQG 128
#endif
extern "C" __global__ void amv_warp_lut(
 const float* __restrict__ X,const unsigned char* __restrict__ P,
 const float* __restrict__ S,const float* __restrict__ A,
 const float* __restrict__ Bias,const unsigned char* __restrict__ Mask,
 float* __restrict__ Y,unsigned int* Counts,
 int N,int M,int K,int E,int QG,int Fixed) {
 constexpr int C=AMV_RMT/32,TG=AMV_RQG/AMV_G;
 int lane=threadIdx.x%32,wn=threadIdx.x/32;
 int T=(K+AMV_G-1)/AMV_G,B=(K+AMV_RQG-1)/AMV_RQG;
 unsigned masks[AMV_RT],any_mask=0;
 float acc[AMV_RT][C];
 #pragma unroll
 for(int r=0;r<AMV_RT;++r) {
   int n=blockIdx.y*(AMV_RW*AMV_RT)+wn+r*AMV_RW;
   unsigned mask=0;
   #pragma unroll
   for(int e=0;e<4;++e)if(e<Fixed && n<N && (!Mask || Mask[n*E+e]))mask|=1u<<e;
   masks[r]=mask;any_mask|=mask;
   #pragma unroll
   for(int c=0;c<C;++c){int m=blockIdx.x*AMV_RMT+lane+32*c;acc[r][c]=(m<M && Bias)?Bias[m]:0;}
 }
 for(int b=0;b<B;++b) {
   float raw[4][AMV_RT][C]={},xs[AMV_RT];
   #pragma unroll
   for(int r=0;r<AMV_RT;++r) {
     int n=blockIdx.y*(AMV_RW*AMV_RT)+wn+r*AMV_RW;float sum=0;
     for(int j=lane;j<AMV_RQG;j+=32)if(n<N && b*AMV_RQG+j<K)sum+=X[(b*AMV_RQG+j)*N+n];
     #pragma unroll
     for(int d=16;d>0;d/=2)sum+=__shfl_down_sync(0xffffffff,sum,d);
     xs[r]=__shfl_sync(0xffffffff,sum,0);
   }
   #pragma unroll 1
   for(int j=0;j<TG;++j)if(b*TG+j<T) {
     int t=b*TG+j;float lut[AMV_RT];
     #pragma unroll
     for(int r=0;r<AMV_RT;++r) {
       int n=blockIdx.y*(AMV_RW*AMV_RT)+wn+r*AMV_RW;
       int digit=lane&15,k=t*AMV_G+(AMV_G==4?(lane/16)*2:0);
       float x0=(n<N && k<K)?X[k*N+n]:0,x1=(n<N && k+1<K)?X[(k+1)*N+n]:0;
       lut[r]=float(digit&3)*x0+float(digit>>2)*x1;
     }
     #pragma unroll
     for(int e=0;e<4;++e)if(e<Fixed && (any_mask&(1u<<e))) {
       #pragma unroll
       for(int c=0;c<C;++c) {
         int m=blockIdx.x*AMV_RMT+lane+32*c;
         unsigned code=m<M?P[(e*T+t)*M+m]:0;
         #pragma unroll
         for(int r=0;r<AMV_RT;++r)if(masks[r]&(1u<<e)) {
           float v=__shfl_sync(0xffffffff,lut[r],code&15);
           #if AMV_G==4
           v+=__shfl_sync(0xffffffff,lut[r],16+(code>>4));
           #endif
           raw[e][r][c]+=v;
         }
       }
     }
   }
   #pragma unroll
   for(int e=0;e<4;++e)if(e<Fixed && (any_mask&(1u<<e))) {
     #pragma unroll
     for(int c=0;c<C;++c) {
       int m=blockIdx.x*AMV_RMT+lane+32*c,idx=(e*M+m)*B+b;
       float scale=m<M?S[idx]:0,offset=m<M?A[idx]:0;
       #pragma unroll
       for(int r=0;r<AMV_RT;++r)if(masks[r]&(1u<<e))acc[r][c]+=scale*raw[e][r][c]+offset*xs[r];
     }
   }
 }
 #pragma unroll
 for(int r=0;r<AMV_RT;++r) {
   int n=blockIdx.y*(AMV_RW*AMV_RT)+wn+r*AMV_RW;
   #pragma unroll
   for(int c=0;c<C;++c) {int m=blockIdx.x*AMV_RMT+lane+32*c;if(n<N && m<M)Y[n*M+m]=acc[r][c];}
 }
 if(Counts && threadIdx.x==0)Counts[blockIdx.y*gridDim.x+blockIdx.x]=T;
}
