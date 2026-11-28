// Experimental full base-4 table: one lookup per code instead of two.
// Tiles preserve four independent slice accumulators until the QG affine step.
#ifndef AMV_LUT_TILE
#define AMV_LUT_TILE 4
#endif
#ifndef AMV_HYBRID
#define AMV_HYBRID 0
#endif
#ifndef AMV_SHAPE_N
#define AMV_SHAPE_N 0
#define AMV_SHAPE_M 0
#define AMV_SHAPE_K 0
#define AMV_SHAPE_E 0
#define AMV_SHAPE_FIXED 0
#endif
extern "C" __global__ void amv_qgroup(
 const float* __restrict__ X,const unsigned char* __restrict__ P,
 const float* __restrict__ S,const float* __restrict__ A,
 const float* __restrict__ Bias,const unsigned char* __restrict__ Mask,
 float* __restrict__ Y,unsigned int* Counts,
 int N_arg,int M_arg,int K_arg,int E_arg,int QG,int Fixed_arg) {
 const int N=AMV_SHAPE_N?AMV_SHAPE_N:N_arg,M=AMV_SHAPE_M?AMV_SHAPE_M:M_arg;
 const int K=AMV_SHAPE_K?AMV_SHAPE_K:K_arg,E=AMV_SHAPE_E?AMV_SHAPE_E:E_arg;
 const int Fixed=AMV_SHAPE_FIXED?AMV_SHAPE_FIXED:Fixed_arg;
 constexpr int H=1<<(2*AMV_G),TG=AMV_QGROUP/AMV_G,C=AMV_QMT/32;
 constexpr int FACTOR_WORDS=TG*(AMV_G==4?32:16),FULL_WORDS=AMV_LUT_TILE*H;
 // All warps use one stride, even when they choose different representations.
 constexpr int STRIDE=AMV_HYBRID && FACTOR_WORDS>FULL_WORDS?FACTOR_WORDS:FULL_WORDS;
 extern __shared__ float L[];
 int lane=threadIdx.x%32,wn=threadIdx.x/32,n=blockIdx.y*AMV_QWARPS+wn;
 int T=(K+AMV_G-1)/AMV_G,B=(K+AMV_QGROUP-1)/AMV_QGROUP;
 int per=(B+AMV_SPLIT_K-1)/AMV_SPLIT_K,first=blockIdx.z*per,last=min(B,first+per);
 unsigned bits=0;
 for(int e=0;e<Fixed;++e)if(n<N && (!Mask || Mask[n*E+e]))bits|=1u<<e;
 float acc[C];
 #pragma unroll
 for(int c=0;c<C;++c) {int m=blockIdx.x*AMV_QMT+(AMV_CHANNEL_LAYOUT?lane*C+c:lane+32*c);acc[c]=(m<M && Bias && blockIdx.z==0)?Bias[m]:0;}
 #if AMV_HYBRID
 if(__popc(bits)<=AMV_HYBRID) {
   constexpr int FH=AMV_G==4?32:16;
   for(int b=first;b<last;++b) {
     for(int i=lane;i<TG*FH;i+=32){
       int t=i/FH,h=i%FH,idx=h%16,k=b*AMV_QGROUP+t*AMV_G+(h/16)*2;
       float a=(n<N && k<K)?X[k*N+n]:0,b1=(n<N && k+1<K)?X[(k+1)*N+n]:0;
       L[wn*STRIDE+i]=float(idx&3)*a+float(idx>>2)*b1;
     }
     float xs=0;
     for(int j=lane;j<AMV_QGROUP;j+=32)if(n<N && b*AMV_QGROUP+j<K)xs+=X[(b*AMV_QGROUP+j)*N+n];
     #pragma unroll
     for(int d=16;d>0;d/=2)xs+=__shfl_down_sync(0xffffffff,xs,d);
     xs=__shfl_sync(0xffffffff,xs,0);
     __syncwarp(0xffffffff);
     for(int e=0;e<Fixed;++e)if(bits&(1u<<e)){
       float raw[C]={};
       for(int start=0;start<TG;start+=2){
         unsigned code[2][C];
         #pragma unroll
         for(int j=0;j<2;++j){
           #pragma unroll
           for(int c=0;c<C;c+=4){
             int m=blockIdx.x*AMV_QMT+lane*C+c,t=start+j;
             if(M%4==0 && m+3<M && t<TG && b*TG+t<T){
               unsigned word=*reinterpret_cast<const unsigned*>(P+(e*T+b*TG+t)*M+m);
               #pragma unroll
               for(int z=0;z<4;++z)code[j][c+z]=(word>>(8*z))&255;
             }else{
               #pragma unroll
               for(int z=0;z<4;++z)code[j][c+z]=(m+z<M && t<TG && b*TG+t<T)?P[(e*T+b*TG+t)*M+m+z]:0;
             }
           }
         }
         #pragma unroll
         for(int j=0;j<2;++j)if(start+j<TG && b*TG+start+j<T){
           #pragma unroll
           for(int c=0;c<C;++c){
             unsigned ix=code[j][c];float v=L[wn*STRIDE+(start+j)*FH+(ix&15)];
             #if AMV_G==4
             v+=L[wn*STRIDE+(start+j)*FH+16+(ix>>4)];
             #endif
             raw[c]+=v;
           }
         }
       }
       #pragma unroll
       for(int c=0;c<C;++c){int m=blockIdx.x*AMV_QMT+lane*C+c;if(m<M){int idx=AMV_META_LAYOUT?(e*B+b)*M+m:(e*M+m)*B+b;acc[c]+=S[idx]*raw[c]+A[idx]*xs;}}
     }
     __syncwarp(0xffffffff);
   }
 } else
 #endif
 {
 for(int b=first;b<last;++b) {
   float raw[4][C]={},xs=0;
   for(int start=0;start<TG;start+=AMV_LUT_TILE) {
     #pragma unroll
     for(int j=0;j<AMV_LUT_TILE;++j) {
       int k=b*AMV_QGROUP+(start+j)*AMV_G;
       float x=(lane<AMV_G && n<N && k+lane<K && start+j<TG)?X[(k+lane)*N+n]:0;
       float a=__shfl_sync(0xffffffff,x,0),b1=__shfl_sync(0xffffffff,x,1);
       #if AMV_G==4
       float c1=__shfl_sync(0xffffffff,x,2),d=__shfl_sync(0xffffffff,x,3);
       xs+=(a+b1)+(c1+d);
       #else
       xs+=a+b1;
       #endif
       #pragma unroll
       for(int idx=lane;idx<H;idx+=32) {
         float v=float(idx&3)*a+float((idx>>2)&3)*b1;
         #if AMV_G==4
         v+=float((idx>>4)&3)*c1+float(idx>>6)*d;
         #endif
         L[wn*STRIDE+j*H+idx]=v;
       }
     }
     __syncwarp(0xffffffff);
     #pragma unroll
     for(int e=0;e<4;++e)if(bits&(1u<<e)) {
       #pragma unroll
       for(int j=0;j<AMV_LUT_TILE;++j)if(start+j<TG && b*TG+start+j<T) {
         unsigned code[C];
         #if AMV_CHANNEL_LAYOUT==2
         #pragma unroll
         for(int c=0;c<C;c+=4) {
           int m=blockIdx.x*AMV_QMT+lane*C+c;
           if(M%4==0 && m+3<M) {
             unsigned word=*reinterpret_cast<const unsigned*>(P+(e*T+b*TG+start+j)*M+m);
             #pragma unroll
             for(int z=0;z<4;++z)code[c+z]=(word>>(8*z))&255;
           } else {
             #pragma unroll
             for(int z=0;z<4;++z)code[c+z]=m+z<M?P[(e*T+b*TG+start+j)*M+m+z]:0;
           }
         }
         #else
         #pragma unroll
         for(int c=0;c<C;++c){int m=blockIdx.x*AMV_QMT+lane+32*c;code[c]=m<M?P[(e*T+b*TG+start+j)*M+m]:0;}
         #endif
         #pragma unroll
         for(int c=0;c<C;++c)raw[e][c]+=L[wn*STRIDE+j*H+code[c]];
       }
     }
     __syncwarp(0xffffffff);
   }
   #pragma unroll
   for(int e=0;e<4;++e)if(bits&(1u<<e)) {
     #pragma unroll
     for(int c=0;c<C;++c) {
       int m=blockIdx.x*AMV_QMT+(AMV_CHANNEL_LAYOUT?lane*C+c:lane+32*c);
       if(m<M) {int idx=AMV_META_LAYOUT?(e*B+b)*M+m:(e*M+m)*B+b;acc[c]+=S[idx]*raw[e][c]+A[idx]*xs;}
     }
   }
 }
 }
 #pragma unroll
 for(int c=0;c<C;++c) {int m=blockIdx.x*AMV_QMT+(AMV_CHANNEL_LAYOUT?lane*C+c:lane+32*c);if(n<N && m<M)Y[(blockIdx.z*N+n)*M+m]=acc[c];}
 if(Counts && threadIdx.x==0)Counts[(blockIdx.z*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x]=max(0,min(T,last*TG)-first*TG);
}
#ifndef AMV_REDUCE_PARTIALS_DEFINED
#define AMV_REDUCE_PARTIALS_DEFINED
extern "C" __global__ void amv_reduce_partials(const float* P,float* Y,int size,int splits) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<size){float v=0;for(int s=0;s<splits;++s)v+=P[s*size+i];Y[i]=v;}
}
#endif
