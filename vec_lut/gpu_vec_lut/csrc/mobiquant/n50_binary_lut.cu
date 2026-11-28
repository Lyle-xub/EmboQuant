// Two binary 8-digit indices share ONE 256-entry FP32 activation LUT.
// Warp lanes remain along m; the explicit offline [E,ceil(K/8),M] uint16
// layout makes adjacent channels coalesced. No assumption of t contiguity.
extern "C" __global__ void amv_n50_binary(
 const float* __restrict__ X,const unsigned short* __restrict__ P,
 const float* __restrict__ S,const float* __restrict__ A,
 const float* __restrict__ Bias,const unsigned char* __restrict__ Mask,float* Y,
 int N,int M,int K,int E,int Fixed){
 constexpr int C=AMV_MT/32,R=AMV_RT;
 extern __shared__ float L[];
 int lane=threadIdx.x%32,w=threadIdx.x/32,n0=(blockIdx.y*AMV_WARPS+w)*R;
 int B=(K+127)/128,T=(K+7)/8,first=B*blockIdx.z/gridDim.z,last=B*(blockIdx.z+1)/gridDim.z;
 unsigned bits[R]={},any=0;
 #pragma unroll
 for(int r=0;r<R;++r){for(int e=0;e<Fixed;++e)if(n0+r<N&&(!Mask||Mask[(n0+r)*E+e]))bits[r]|=1u<<e;any|=bits[r];}
 float acc[R][C];
 #pragma unroll
 for(int r=0;r<R;++r){
   #pragma unroll
   for(int c=0;c<C;++c){int m=blockIdx.x*AMV_MT+lane*C+c;acc[r][c]=(m<M&&Bias&&blockIdx.z==0)?Bias[m]:0;}
 }
 for(int b=first;b<last;++b){
   float raw[4][R][C]={},xs[R]={};
   for(int j=0;j<16;++j){
     int t=b*16+j;
     #pragma unroll
     for(int r=0;r<R;++r){
       float v=lane<8&&n0+r<N&&t*8+lane<K?X[(t*8+lane)*N+n0+r]:0;
       float x[8];
       #pragma unroll
       for(int d=0;d<8;++d){x[d]=__shfl_sync(0xffffffff,v,d);xs[r]+=x[d];}
       #if AMV_BUILD
       float lo=0,hi=0;
       #pragma unroll
       for(int d=0;d<4;++d){lo+=float((lane>>d)&1)*x[d];hi+=float((lane>>d)&1)*x[4+d];}
       #pragma unroll
       for(int i=0;i<8;++i){int idx=lane+32*i;float hv=__shfl_sync(0xffffffff,hi,idx>>4);L[(w*256+idx)*R+r]=lo+hv;}
       #else
       #pragma unroll
       for(int idx=lane;idx<256;idx+=32){float value=0;
         #pragma unroll
         for(int d=0;d<8;++d)value+=float((idx>>d)&1)*x[d];
         L[(w*256+idx)*R+r]=value;
       }
       #endif
     }
     __syncwarp();
     #pragma unroll
     for(int e=0;e<4;++e)if(any&(1u<<e)){
       unsigned code[C];
       #pragma unroll
       for(int c=0;c<C;c+=2){
         int m=blockIdx.x*AMV_MT+lane*C+c;
         if(C>=2&&M%2==0&&m+1<M&&t<T){unsigned word=*reinterpret_cast<const unsigned*>(P+(e*T+t)*M+m);code[c]=word&65535;if(c+1<C)code[c+1]=word>>16;}
         else{code[c]=m<M&&t<T?P[(e*T+t)*M+m]:0;if(c+1<C)code[c+1]=m+1<M&&t<T?P[(e*T+t)*M+m+1]:0;}
       }
       #pragma unroll
       for(int c=0;c<C;++c){
         #pragma unroll
         for(int r=0;r<R;++r)if(bits[r]&(1u<<e)){
           float a=L[(w*256+(code[c]&255))*R+r],h=L[(w*256+(code[c]>>8))*R+r];
           raw[e][r][c]+=a+2.0f*h;
         }
       }
     }
     __syncwarp();
   }
   #pragma unroll
   for(int e=0;e<4;++e)if(any&(1u<<e)){
     #pragma unroll
     for(int c=0;c<C;++c){int m=blockIdx.x*AMV_MT+lane*C+c;if(m<M){float s=S[(e*B+b)*M+m],a=A[(e*B+b)*M+m];
       #pragma unroll
       for(int r=0;r<R;++r)if(bits[r]&(1u<<e))acc[r][c]+=s*raw[e][r][c]+a*xs[r];
     }}
   }
 }
 #pragma unroll
 for(int r=0;r<R;++r){
   #pragma unroll
   for(int c=0;c<C;++c){int m=blockIdx.x*AMV_MT+lane*C+c;if(n0+r<N&&m<M)Y[(blockIdx.z*N+n0+r)*M+m]=acc[r][c];}
 }
}
extern "C" __global__ void amv_binary_reduce(const float* P,float* Y,int size,int splits){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<size){float v=0;for(int s=0;s<splits;++s)v+=P[s*size+i];Y[i]=v;}
}
