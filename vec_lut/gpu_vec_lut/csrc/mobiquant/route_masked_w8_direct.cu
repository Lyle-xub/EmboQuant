// E4 official-only packed bytes. Every route reads 8 bits/weight, even base.
extern "C" __global__ void amv_w8_direct(
 const float* X,const unsigned* P,const float* S,const float* Z,
 const float* Bias,const unsigned char* Mask,float* Y,
 int N,int M,int K,int E,int Fixed){
 constexpr int C=AMV_MT/32;
 int lane=threadIdx.x%32,w=threadIdx.x/32,n=blockIdx.y*AMV_WARPS+w;
 int B=(K+127)/128,T=(K+3)/4;
 int first=B*blockIdx.z/gridDim.z,last=B*(blockIdx.z+1)/gridDim.z;
 unsigned route=192;int h[3]={};
 for(int e=1;e<Fixed;++e)if(n<N&&(!Mask||Mask[n*E+e]))h[e-1]=1;
 route|=h[0]*48|h[1]*12|h[2]*3;
 float residual=-1.5f*(16*h[0]+4*h[1]+h[2]);float acc[C];
 #pragma unroll
 for(int c=0;c<C;++c){int m=blockIdx.x*AMV_MT+lane+c*32;acc[c]=(m<M&&Bias&&blockIdx.z==0)?Bias[m]:0;}
 for(int b=first;b<last;++b){
   float raw[C]={},xs=0;
   for(int t=0;t<32&&b*32+t<T;++t){
     int k=b*128+4*t;float x[4];
     #pragma unroll
     for(int j=0;j<4;++j){x[j]=n<N&&k+j<K?X[(k+j)*N+n]:0;xs+=x[j];}
     #pragma unroll
     for(int c=0;c<C;++c){int m=blockIdx.x*AMV_MT+lane+c*32;unsigned word=m<M?P[(b*32+t)*M+m]:0;
       #pragma unroll
       for(int j=0;j<4;++j)raw[c]+=float((word>>(8*j))&route)*x[j];
     }
   }
   #pragma unroll
   for(int c=0;c<C;++c){int m=blockIdx.x*AMV_MT+lane+c*32;if(m<M){float beta=64*(.5f-Z[b*M+m])+residual;acc[c]+=(S[b*M+m]/64)*(raw[c]+beta*xs);}}
 }
 #pragma unroll
 for(int c=0;c<C;++c){int m=blockIdx.x*AMV_MT+lane+c*32;if(n<N&&m<M)Y[(blockIdx.z*N+n)*M+m]=acc[c];}
}
extern "C" __global__ void amv_review_reduce(const float* P,float* Y,int size,int splits){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<size){float v=0;for(int s=0;s<splits;++s)v+=P[s*size+i];Y[i]=v;}
}
