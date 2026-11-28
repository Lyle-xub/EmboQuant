#ifndef AMV_G
#define AMV_G 4
#endif
extern "C" __global__ void amv_global_build(const float* X,float* L,int N,int K) {
 const int Q=1<<(2*AMV_G),T=(K+AMV_G-1)/AMV_G;
 int z=blockIdx.x*blockDim.x+threadIdx.x;
 if(z>=T*Q*N)return;
 int n=z%N,idx=(z/N)%Q,t=z/(N*Q); float v=0;
 #pragma unroll
 for(int j=0;j<AMV_G;++j) if(t*AMV_G+j<K) v+=float((idx>>(2*j))&3)*X[(t*AMV_G+j)*N+n];
 L[z]=v;
}
extern "C" __global__ void amv_global_lookup(
 const float* X,const unsigned char* P,const float* S,const float* A,
 const float* Bias,const unsigned char* Mask,float* Y,const float* L,
 int N,int M,int K,int E,int QG,int Fixed) {
 int z=blockIdx.x*blockDim.x+threadIdx.x,n=z%N,m=z/N;
 if(m>=M)return;
 const int T=(K+AMV_G-1)/AMV_G,B=(K+QG-1)/QG,Q=1<<(2*AMV_G);
 float y=Bias?Bias[m]:0;
 for(int b=0;b<B;++b) {
   float xs=0;
   for(int k=b*QG;k<(b+1)*QG && k<K;++k) xs+=X[k*N+n];
   for(int e=0;e<Fixed;++e) if(!Mask || Mask[n*E+e]) {
     float raw=0;
     for(int t=b*QG/AMV_G;t<(b+1)*QG/AMV_G && t<T;++t)
       raw+=L[(t*Q+P[(e*T+t)*M+m])*N+n];
     int i=(e*M+m)*B+b;
     y+=S[i]*raw+A[i]*xs;
   }
 }
 Y[n*M+m]=y;
}
