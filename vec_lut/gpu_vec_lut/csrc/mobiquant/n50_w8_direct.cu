// Official E4 affine identity only. Reuse each 4-weight word across R tokens.
// FP32 arithmetic throughout, compiled --fmad=false; no table or CTA barriers.
extern "C" __global__ void amv_n50_w8(
 const float* __restrict__ X,const unsigned* __restrict__ P,
 const float* __restrict__ S,const float* __restrict__ Z,
 const float* __restrict__ Bias,const unsigned char* __restrict__ Mask,float* Y,
 int N,int M,int K,int E,int Fixed){
 constexpr int C=AMV_MT/32,R=AMV_RT;
 int lane=threadIdx.x%32,w=threadIdx.x/32,n0=(blockIdx.y*AMV_WARPS+w)*R;
 int B=(K+127)/128,T=(K+3)/4;
 int first=B*blockIdx.z/gridDim.z,last=B*(blockIdx.z+1)/gridDim.z;
 unsigned route[R];float residual[R],acc[R][C];
 #pragma unroll
 for(int r=0;r<R;++r){
   int h[3]={};for(int e=1;e<Fixed;++e)if(n0+r<N&&(!Mask||Mask[(n0+r)*E+e]))h[e-1]=1;
   route[r]=192|h[0]*48|h[1]*12|h[2]*3;
   residual[r]=-1.5f*(16*h[0]+4*h[1]+h[2]);
   #pragma unroll
   for(int c=0;c<C;++c){int m=blockIdx.x*AMV_MT+lane+c*32;acc[r][c]=(m<M&&Bias&&blockIdx.z==0)?Bias[m]:0;}
 }
 for(int b=first;b<last;++b){
   float raw[R][C]={},xs[R]={};
   for(int start=0;start<32;start+=AMV_BATCH){
     float x[AMV_BATCH][R][4];unsigned words[AMV_BATCH][C];
     #pragma unroll
     for(int h=0;h<AMV_BATCH;++h){
     int t=start+h,k=b*128+4*t;
     #pragma unroll
     for(int r=0;r<R;++r){
       #pragma unroll
       for(int j=0;j<4;++j){x[h][r][j]=n0+r<N&&k+j<K?X[(k+j)*N+n0+r]:0;xs[r]+=x[h][r][j];}
     }
     #pragma unroll
     for(int c=0;c<C;++c){int m=blockIdx.x*AMV_MT+lane+c*32;words[h][c]=m<M&&b*32+t<T?P[(b*32+t)*M+m]:0;}
     }
     #pragma unroll
     for(int h=0;h<AMV_BATCH;++h){
     #pragma unroll
     for(int c=0;c<C;++c){unsigned word=words[h][c];
       #pragma unroll
       for(int j=0;j<4;++j){unsigned byte=(word>>(8*j))&255;
         #pragma unroll
         for(int r=0;r<R;++r)raw[r][c]+=float(byte&route[r])*x[h][r][j];
       }
     }
     }
   }
   #pragma unroll
   for(int c=0;c<C;++c){int m=blockIdx.x*AMV_MT+lane+c*32;if(m<M){float scale=S[b*M+m]/64,beta0=64*(.5f-Z[b*M+m]);
     #pragma unroll
     for(int r=0;r<R;++r)acc[r][c]+=scale*(raw[r][c]+(beta0+residual[r])*xs[r]);
   }}
 }
 #pragma unroll
 for(int r=0;r<R;++r){
   #pragma unroll
   for(int c=0;c<C;++c){int m=blockIdx.x*AMV_MT+lane+c*32;if(n0+r<N&&m<M)Y[(blockIdx.z*N+n0+r)*M+m]=acc[r][c];}
 }
}
extern "C" __global__ void amv_binary_reduce(const float* P,float* Y,int size,int splits){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<size){float v=0;for(int s=0;s<splits;++s)v+=P[s*size+i];Y[i]=v;}
}
