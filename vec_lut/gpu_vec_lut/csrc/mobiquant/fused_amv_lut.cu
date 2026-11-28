#ifndef AMV_G
#define AMV_G 4
#endif
#ifndef AMV_NT
#define AMV_NT 32
#endif
#ifndef AMV_MT
#define AMV_MT 4
#endif
#ifndef AMV_WARPS
#define AMV_WARPS 4
#endif
#ifndef AMV_BUILDER
#define AMV_BUILDER 0
#endif
#ifndef AMV_UNROLL
#define AMV_UNROLL 0
#endif
#ifndef AMV_KT
#define AMV_KT 1
#endif
#ifndef AMV_BANK_PAD
#define AMV_BANK_PAD 0
#endif
#ifndef AMV_CACHE_MASK
#define AMV_CACHE_MASK 0
#endif
#ifndef AMV_PREFETCH
#define AMV_PREFETCH 0
#endif
// Each lane owns tokens; each warp (or token subwarp) owns output channels.
// Every t is built ONCE per CTA, outside the slice loop.
extern "C" __global__ void amv_fused(
 const float* X,const unsigned char* P,const float* S,const float* A,
 const float* Bias,const unsigned char* Mask,float* Y,unsigned int* Counts,
 int N,int M,int K,int E,int QG,int Fixed) {
 constexpr int Q=1<<(2*AMV_G), THREADS=32*AMV_WARPS;
 constexpr int ENTRIES=(AMV_BUILDER==3 && AMV_G==4)?32:Q;
 constexpr int PNT=(AMV_BANK_PAD && AMV_BUILDER==3 && AMV_NT<32)?32:AMV_NT;
 constexpr int OWNERS=THREADS/AMV_NT, C=(AMV_MT+OWNERS-1)/OWNERS;
 extern __shared__ float L[];
 int nt=threadIdx.x%AMV_NT,owner=threadIdx.x/AMV_NT,n=blockIdx.y*AMV_NT+nt;
 int T=(K+AMV_G-1)/AMV_G,B=(K+QG-1)/QG;
 unsigned mask_bits=0;
 #if AMV_CACHE_MASK
 #pragma unroll
 for(int e=0;e<4;++e) if(e<Fixed && n<N && (!Mask || Mask[n*E+e])) mask_bits|=1u<<e;
 #endif
 float acc[C];
 #pragma unroll
 for(int c=0;c<C;++c) {
   int off=owner+c*OWNERS,m=blockIdx.x*AMV_MT+off;
   acc[c]=(off<AMV_MT && m<M && Bias)?Bias[m]:0;
 }
 unsigned int builds=0;
 for(int b=0;b<B;++b) {
   float raw[4][C]={}; float xs=0;
   for(int k=b*QG;k<(b+1)*QG && k<K;++k) if(n<N) xs+=X[k*N+n];
   for(int tile_t=b*QG/AMV_G;tile_t<(b+1)*QG/AMV_G && tile_t<T;tile_t+=AMV_KT) {
     #if AMV_PREFETCH
     // Independent global reads are issued before LUT construction and its barrier.
     unsigned codes[AMV_KT][4][C];
     #pragma unroll
     for(int kt=0;kt<AMV_KT;++kt) {
       #pragma unroll
       for(int e=0;e<4;++e) {
         #pragma unroll
         for(int c=0;c<C;++c) {
           int off=owner+c*OWNERS,m=blockIdx.x*AMV_MT+off,t=tile_t+kt;
           codes[kt][e][c]=(e<Fixed && t<T && off<AMV_MT && m<M)?P[(e*T+t)*M+m]:0;
         }
       }
     }
     #endif
     #if AMV_BUILDER == 3
     // Exact factorized representation: 16 low + 16 high entries for g4.
     // Build several consecutive small groups before one CTA barrier.
     for(int i=threadIdx.x;i<AMV_KT*ENTRIES*PNT;i+=THREADS) {
       int kt=i/(ENTRIES*PNT),h=(i/PNT)%ENTRIES;
       int tn=blockIdx.y*AMV_NT+(i%PNT)%AMV_NT,t=tile_t+kt;
       int j=(h/16)*2,idx=h%16;
       float x0=(tn<N && t<T && t*AMV_G+j<K && t*AMV_G<(b+1)*QG)?X[(t*AMV_G+j)*N+tn]:0;
       float x1=(tn<N && t<T && t*AMV_G+j+1<K && t*AMV_G<(b+1)*QG)?X[(t*AMV_G+j+1)*N+tn]:0;
       L[i]=float(idx&3)*x0+float(idx>>2)*x1;
     }
     #else
     int t=tile_t;
     #if AMV_BUILDER == 1 && AMV_G == 4
     // Two 16-entry half tables, followed by the shared 256-entry table.
     float* H=L+Q*AMV_NT;
     for(int i=threadIdx.x;i<32*AMV_NT;i+=THREADS) {
       int h=i/AMV_NT,tn=blockIdx.y*AMV_NT+i%AMV_NT;
       int j=(h/16)*2,idx=h%16;
       float x0=(tn<N && t*4+j<K)?X[(t*4+j)*N+tn]:0;
       float x1=(tn<N && t*4+j+1<K)?X[(t*4+j+1)*N+tn]:0;
       H[i]=float(idx&3)*x0+float(idx>>2)*x1;
     }
     __syncthreads();
     for(int i=threadIdx.x;i<Q*AMV_NT;i+=THREADS) {
       int idx=i/AMV_NT,tn=i%AMV_NT;
       L[i]=H[(idx&15)*AMV_NT+tn]+H[(16+(idx>>4))*AMV_NT+tn];
     }
     #elif AMV_BUILDER == 2
     // DP expansion: newly generated ranges only read the previous prefix.
     if(threadIdx.x<AMV_NT)L[threadIdx.x]=0;
     __syncthreads();
     #pragma unroll
     for(int j=0;j<AMV_G;++j) {
       int prefix=1<<(2*j);
       for(int i=threadIdx.x;i<3*prefix*AMV_NT;i+=THREADS) {
         int idx=i/AMV_NT,tn=i%AMV_NT,n0=blockIdx.y*AMV_NT+tn;
         int digit=idx/prefix+1,base=idx%prefix;
         float xv=(n0<N && t*AMV_G+j<K)?X[(t*AMV_G+j)*N+n0]:0;
         L[(digit*prefix+base)*AMV_NT+tn]=L[base*AMV_NT+tn]+float(digit)*xv;
       }
       __syncthreads();
     }
     #else
     for(int i=threadIdx.x;i<Q*AMV_NT;i+=THREADS) {
       int idx=i/AMV_NT,tn=blockIdx.y*AMV_NT+i%AMV_NT;
       float v=0;
       #pragma unroll
       for(int j=0;j<AMV_G;++j) if(tn<N && t*AMV_G+j<K)
         v+=float((idx>>(2*j))&3)*X[(t*AMV_G+j)*N+tn];
       L[i]=v;
     }
     #endif
     #endif
     __syncthreads();
     #pragma unroll
     for(int kt=0;kt<AMV_KT;++kt) {
     int t=tile_t+kt;
     if(t<T && t*AMV_G<(b+1)*QG) {
     ++builds;
     #if AMV_UNROLL
     #pragma unroll
     #endif
     for(int e=0;e<(AMV_UNROLL?4:Fixed);++e) if(e<Fixed) {
       bool active=AMV_CACHE_MASK?bool(mask_bits&(1u<<e)):(n<N && (!Mask || Mask[n*E+e]));
       unsigned active_lanes=__ballot_sync(0xffffffff,active);
       if(active_lanes && active) {
         #pragma unroll
         for(int c=0;c<C;++c) {
           int off=owner+c*OWNERS,m=blockIdx.x*AMV_MT+off;
           if(off<AMV_MT && m<M) {
             #if AMV_PREFETCH
             unsigned int code=codes[kt][e][c];
             #else
             unsigned int code=P[(e*T+t)*M+m];
             #endif
             #if AMV_BUILDER == 3 && AMV_G == 4
             int col=threadIdx.x%PNT;
             float v=L[(kt*32+(code&15))*PNT+col]+L[(kt*32+16+(code>>4))*PNT+col];
             #else
             float v=L[(kt*ENTRIES+code)*PNT+threadIdx.x%PNT];
             #endif
             raw[e][c]+=v;
           }
         }
       }
     }
     }
     }
     __syncthreads();
   }
   #if AMV_UNROLL
   #pragma unroll
   #endif
   for(int e=0;e<(AMV_UNROLL?4:Fixed);++e) if(e<Fixed && (AMV_CACHE_MASK?bool(mask_bits&(1u<<e)):(n<N && (!Mask || Mask[n*E+e])))) {
     #pragma unroll
     for(int c=0;c<C;++c) {
       int off=owner+c*OWNERS,m=blockIdx.x*AMV_MT+off;
       if(off<AMV_MT && m<M) {
         int i=(e*M+m)*B+b;
         acc[c]+=S[i]*raw[e][c]+A[i]*xs;
       }
     }
   }
 }
 #pragma unroll
 for(int c=0;c<C;++c) {
   int off=owner+c*OWNERS,m=blockIdx.x*AMV_MT+off;
   if(n<N && off<AMV_MT && m<M)Y[n*M+m]=acc[c];
 }
 if(Counts && threadIdx.x==0)Counts[blockIdx.y*gridDim.x+blockIdx.x]=builds;
}
