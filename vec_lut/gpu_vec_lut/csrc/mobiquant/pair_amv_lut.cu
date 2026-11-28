// Vector LUT entries interleave 2/4 tokens. Each packed load and nibble decode
// serves those tokens; ld.shared.v2/v4 consumes adjacent FP32 table entries.
// Inactive residuals are gated at the affine step, never treated as a prefix.
extern "C" __global__ void amv_qgroup(
 const float* __restrict__ X,const unsigned char* __restrict__ P,
 const float* __restrict__ S,const float* __restrict__ A,
 const float* __restrict__ Bias,const unsigned char* __restrict__ Mask,
 float* __restrict__ Y,unsigned int* Counts,
 int N,int M,int K,int E,int QG,int Fixed) {
 constexpr int H=AMV_G==4?32:16,TG=AMV_QGROUP/AMV_G,C=AMV_QMT/32,R=AMV_RT;
 extern __shared__ float L[];
 int lane=threadIdx.x%32,wn=threadIdx.x/32,n0=(blockIdx.y*AMV_QWARPS+wn)*R;
 int T=(K+AMV_G-1)/AMV_G,B=(K+AMV_QGROUP-1)/AMV_QGROUP;
 int per=(B+AMV_SPLIT_K-1)/AMV_SPLIT_K,first=blockIdx.z*per,last=min(B,first+per);
 unsigned bits[R]={},any=0;
 #pragma unroll
 for(int r=0;r<R;++r){for(int e=0;e<Fixed;++e)if(n0+r<N && (!Mask || Mask[(n0+r)*E+e]))bits[r]|=1u<<e;any|=bits[r];}
 float acc[R][C];
 #pragma unroll
 for(int r=0;r<R;++r){
   #pragma unroll
   for(int c=0;c<C;++c){int m=blockIdx.x*AMV_QMT+lane+32*c;acc[r][c]=(m<M && Bias && blockIdx.z==0)?Bias[m]:0;}
 }
 for(int b=first;b<last;++b){
   for(int i=lane;i<TG*H;i+=32){
     int t=i/H,h=i%H,idx=h%16,k=b*AMV_QGROUP+t*AMV_G+(h/16)*2;
     #pragma unroll
     for(int r=0;r<R;++r){
       float a=(n0+r<N && k<K)?X[k*N+n0+r]:0,b1=(n0+r<N && k+1<K)?X[(k+1)*N+n0+r]:0;
       L[((wn*TG*H+i)*R)+r]=float(idx&3)*a+float(idx>>2)*b1;
     }
   }
   float xs[R]={};
   #pragma unroll
   for(int r=0;r<R;++r){
     for(int j=lane;j<AMV_QGROUP;j+=32)if(n0+r<N && b*AMV_QGROUP+j<K)xs[r]+=X[(b*AMV_QGROUP+j)*N+n0+r];
     #pragma unroll
     for(int d=16;d>0;d/=2)xs[r]+=__shfl_down_sync(0xffffffff,xs[r],d);
     xs[r]=__shfl_sync(0xffffffff,xs[r],0);
   }
   __syncwarp(0xffffffff);
   for(int e=0;e<Fixed;++e)if(any&(1u<<e)){
     float raw[R][C]={};
     for(int start=0;start<TG;start+=AMV_CODE_BATCH){
       unsigned batch[AMV_CODE_BATCH][C];
       #pragma unroll
       for(int j=0;j<AMV_CODE_BATCH;++j){
         #pragma unroll
         for(int c=0;c<C;++c){int m=blockIdx.x*AMV_QMT+lane+32*c,t=start+j;batch[j][c]=(m<M && t<TG && b*TG+t<T)?P[(e*T+b*TG+t)*M+m]:0;}
       }
       #pragma unroll
       for(int j=0;j<AMV_CODE_BATCH;++j)if(start+j<TG && b*TG+start+j<T){
         #pragma unroll
         for(int c=0;c<C;++c){
           unsigned code=batch[j][c];int base=(wn*TG+start+j)*H;
           #if AMV_RT==2
           float2 lo=reinterpret_cast<const float2*>(L)[base+(code&15)];
           #if AMV_G==4
           float2 hi=reinterpret_cast<const float2*>(L)[base+16+(code>>4)];lo.x+=hi.x;lo.y+=hi.y;
           #endif
           raw[0][c]+=lo.x;raw[1][c]+=lo.y;
           #else
           float4 lo=reinterpret_cast<const float4*>(L)[base+(code&15)];
           #if AMV_G==4
           float4 hi=reinterpret_cast<const float4*>(L)[base+16+(code>>4)];lo.x+=hi.x;lo.y+=hi.y;lo.z+=hi.z;lo.w+=hi.w;
           #endif
           raw[0][c]+=lo.x;raw[1][c]+=lo.y;raw[2][c]+=lo.z;raw[3][c]+=lo.w;
           #endif
         }
       }
     }
     #pragma unroll
     for(int c=0;c<C;++c){
       int m=blockIdx.x*AMV_QMT+lane+32*c;
       if(m<M){int idx=AMV_META_LAYOUT?(e*B+b)*M+m:(e*M+m)*B+b;float s=S[idx],a=A[idx];
         #pragma unroll
         for(int r=0;r<R;++r)if(bits[r]&(1u<<e))acc[r][c]+=s*raw[r][c]+a*xs[r];
       }
     }
   }
   __syncwarp(0xffffffff);
 }
 #pragma unroll
 for(int r=0;r<R;++r){
   #pragma unroll
   for(int c=0;c<C;++c){int m=blockIdx.x*AMV_QMT+lane+32*c;if(n0+r<N && m<M)Y[(blockIdx.z*N+n0+r)*M+m]=acc[r][c];}
 }
 if(Counts && threadIdx.x==0)Counts[(blockIdx.z*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x]=max(0,min(T,last*TG)-first*TG);
}
extern "C" __global__ void amv_reduce_partials(const float* P,float* Y,int size,int splits){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<size){float v=0;for(int s=0;s<splits;++s)v+=P[s*size+i];Y[i]=v;}
}
