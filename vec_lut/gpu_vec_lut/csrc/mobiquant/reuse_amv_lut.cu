// Shared factorized QG tables, with one packed-code load reused by RT tokens.
#ifndef AMV_G
#define AMV_G 4
#endif
#ifndef AMV_RW
#define AMV_RW 4
#endif
#ifndef AMV_RMT
#define AMV_RMT 128
#endif
#ifndef AMV_RT
#define AMV_RT 2
#endif
#ifndef AMV_RQG
#define AMV_RQG 128
#endif
#ifndef AMV_RUNROLL
#define AMV_RUNROLL 4
#endif
extern "C" __global__ void amv_reuse_lut(
 const float* __restrict__ X,const unsigned char* __restrict__ P,
 const float* __restrict__ S,const float* __restrict__ A,
 const float* __restrict__ Bias,const unsigned char* __restrict__ Mask,
 float* __restrict__ Y,unsigned int* Counts,
 int N,int M,int K,int E,int QG,int Fixed) {
 constexpr int H=AMV_G==4?32:16,TG=AMV_RQG/AMV_G,C=AMV_RMT/32,NT=AMV_RW*AMV_RT;
 extern __shared__ float L[];
 const int lane=threadIdx.x%32,wn=threadIdx.x/32,T=(K+AMV_G-1)/AMV_G,B=(K+AMV_RQG-1)/AMV_RQG;
 unsigned masks[AMV_RT]={},any=0;
 float acc[AMV_RT][C];
 #pragma unroll
 for(int r=0;r<AMV_RT;++r) {
   int n=blockIdx.y*NT+wn+r*AMV_RW;
   #pragma unroll
   for(int e=0;e<4;++e)if(e<Fixed && n<N && (!Mask||Mask[n*E+e]))masks[r]|=1u<<e;
   any|=masks[r];
   #pragma unroll
   for(int c=0;c<C;++c) {int m=blockIdx.x*AMV_RMT+lane+32*c;acc[r][c]=(m<M && Bias)?Bias[m]:0;}
 }
 for(int b=0;b<B;++b) {
   for(int i=threadIdx.x;i<NT*TG*H;i+=AMV_RW*32) {
     int tn=blockIdx.y*NT+i/(TG*H),t=(i/H)%TG,h=i%H,idx=h%16,k=b*AMV_RQG+t*AMV_G+(h/16)*2;
     float x0=(tn<N && k<K)?X[k*N+tn]:0,x1=(tn<N && k+1<K)?X[(k+1)*N+tn]:0;
     L[i]=float(idx&3)*x0+float(idx>>2)*x1;
   }
   float xs[AMV_RT]={};
   #pragma unroll
   for(int r=0;r<AMV_RT;++r) {
     int n=blockIdx.y*NT+wn+r*AMV_RW;
     for(int j=lane;j<AMV_RQG;j+=32)if(n<N && b*AMV_RQG+j<K)xs[r]+=X[(b*AMV_RQG+j)*N+n];
     #pragma unroll
     for(int d=16;d>0;d/=2)xs[r]+=__shfl_down_sync(0xffffffff,xs[r],d);
     xs[r]=__shfl_sync(0xffffffff,xs[r],0);
   }
   __syncthreads();
   for(int e=0;e<Fixed;++e)if(any&(1u<<e)) {
     float raw[AMV_RT][C]={};
     #if AMV_RUNROLL==4
     #pragma unroll 4
     #elif AMV_RUNROLL==8
     #pragma unroll 8
     #else
     #pragma unroll 1
     #endif
     for(int t=0;t<TG;++t)if(b*TG+t<T) {
       #pragma unroll
       for(int c=0;c<C;++c) {
         int m=blockIdx.x*AMV_RMT+lane+32*c;
         if(m<M) {
           unsigned code=P[(e*T+b*TG+t)*M+m];
           #pragma unroll
           for(int r=0;r<AMV_RT;++r)if(masks[r]&(1u<<e)) {
             float v=L[((wn+r*AMV_RW)*TG+t)*H+(code&15)];
             #if AMV_G==4
             v+=L[((wn+r*AMV_RW)*TG+t)*H+16+(code>>4)];
             #endif
             raw[r][c]+=v;
           }
         }
       }
     }
     #pragma unroll
     for(int c=0;c<C;++c) {
       int m=blockIdx.x*AMV_RMT+lane+32*c;
       if(m<M) {
         int idx=(e*M+m)*B+b;float scale=S[idx],offset=A[idx];
         #pragma unroll
         for(int r=0;r<AMV_RT;++r)if(masks[r]&(1u<<e))acc[r][c]+=scale*raw[r][c]+offset*xs[r];
       }
     }
   }
   __syncthreads();
 }
 #pragma unroll
 for(int r=0;r<AMV_RT;++r) {
   int n=blockIdx.y*NT+wn+r*AMV_RW;
   #pragma unroll
   for(int c=0;c<C;++c) {int m=blockIdx.x*AMV_RMT+lane+32*c;if(n<N && m<M)Y[n*M+m]=acc[r][c];}
 }
 if(Counts && threadIdx.x==0)Counts[blockIdx.y*gridDim.x+blockIdx.x]=T;
}
