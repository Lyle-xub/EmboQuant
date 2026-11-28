// Optional reuse of input loads for U; optional offline t-word32 codes.
#ifndef AMV_CHUNK_REUSE_U
#define AMV_CHUNK_REUSE_U 1
#endif
#ifndef AMV_CHUNK_WORD32
#define AMV_CHUNK_WORD32 0
#endif
// Official s0/z0 weighted accumulation (explicit structure only): fused streamed factorized LUT in Shared Memory.
// 50 action tokens (padded to 64) share ONE prefix depth for this AE layer/step.
// Warp lanes are Tokens. Each Warp processes an output channel (or several).
// CTA builds small K tiles and immediately consumes them for its M tile.
// L2 opt-in experiment: token tile 32/64 and wider output reuse; original retained.
#ifndef AMV_CHUNK_WARPS
#define AMV_CHUNK_WARPS 4
#endif
#ifndef AMV_CHUNK_OUTS_PER_WARP
#define AMV_CHUNK_OUTS_PER_WARP 2
#endif
#ifndef AMV_CHUNK_KT
#define AMV_CHUNK_KT 4
#endif

#ifndef AMV_CHUNK_NT
#define AMV_CHUNK_NT 32
#endif
extern "C" __global__ void amv_chunk_fused_lookup(
 const float* __restrict__ XT,
 const unsigned char* __restrict__ P,
 const float* __restrict__ S,
 const float* __restrict__ A,
 const float* __restrict__ Bias,
 const int* __restrict__ Depth,
 float* __restrict__ Output,
 int N,int M,int K,int E,int QG,int Splits) {
 constexpr int PAD=AMV_CHUNK_NT, R=PAD/32, ENTRY=32, C=AMV_CHUNK_OUTS_PER_WARP;
 const int nbase=int(blockIdx.y)*PAD;
 extern __shared__ float Buffer[];
 float* L=Buffer;
 float* U=Buffer+AMV_CHUNK_KT*ENTRY*PAD;
 const int lane=threadIdx.x%32,warp=threadIdx.x/32;
 const int T=(K+3)/4,B=(K+QG-1)/QG,TG=QG/4;
 const int first=(B*int(blockIdx.z))/Splits;
 const int last=(B*(int(blockIdx.z)+1))/Splits;
 const int depth=Depth[0];
 // Verified device tensor supplied from ChunkPrecisionPlan (depth 1..E).
 // All warps execute identical barrier loops, including padded lanes/outputs.
 const int mbase=int(blockIdx.x)*AMV_CHUNK_WARPS*C+warp;
 float acc[R][C];
 #pragma unroll
 for(int r=0;r<R;++r) {
   #pragma unroll
   for(int c=0;c<C;++c){int m=mbase+c*AMV_CHUNK_WARPS;
     acc[r][c]=m<M && blockIdx.z==0 && Bias ? Bias[m] : 0.0f;
   }
 }
 for(int b=first;b<last;++b){
   float usum[R]={};
   #if !AMV_CHUNK_REUSE_U
   // Input-group sum reused across all Slices and output channels.
   if(warp==0){
     #pragma unroll
     for(int r=0;r<R;++r){const int n=lane+32*r;float sum=0.0f;
       if(nbase+n<N) for(int j=0;j<QG && b*QG+j<K;++j)
         sum+=XT[(b*QG+j)*N+nbase+n];
       U[n]=sum;
     }
   }
   __syncthreads();
   #endif
   float raw[R][C]={};
   for(int start=0;start<TG;start+=AMV_CHUNK_KT){
     // Build: all warps participate. Each warp owns one or more t tiles;
     // lanes own Token positions; two 32-token segments fill padded H=64.
     for(int tile=warp;tile<AMV_CHUNK_KT;tile+=AMV_CHUNK_WARPS){
       const int t=b*TG+start+tile;
       #pragma unroll
       for(int r=0;r<R;++r){
         const int n=lane+32*r,k=t*4;
         const bool valid=(start+tile<TG && t<T && nbase+n<N);
         const float x0=valid&&k<K   ?XT[ k   *N+nbase+n]:0.0f;
         const float x1=valid&&k+1<K ?XT[(k+1)*N+nbase+n]:0.0f;
         const float x2=valid&&k+2<K ?XT[(k+2)*N+nbase+n]:0.0f;
         const float x3=valid&&k+3<K ?XT[(k+3)*N+nbase+n]:0.0f;
         #if AMV_CHUNK_REUSE_U
         usum[r]+=((x0+x1)+x2)+x3;
         #endif
         #pragma unroll
         for(int ix=0;ix<16;++ix){
           L[(tile*ENTRY+ix)*PAD+n]=float(ix&3)*x0+float(ix>>2)*x1;
           L[(tile*ENTRY+16+ix)*PAD+n]=float(ix&3)*x2+float(ix>>2)*x3;
         }
       }
     }
     #if AMV_CHUNK_REUSE_U
     if(start+AMV_CHUNK_KT>=TG){
       #pragma unroll
       for(int r=0;r<R;++r)U[warp*PAD+lane+32*r]=usum[r];
     }
     #endif
     __syncthreads();
     if(depth>=1 && depth<=E){
       
       #pragma unroll
       for(int e=0;e<4;++e) if(e<depth){
         #pragma unroll
         for(int c=0;c<C;++c){const int m=mbase+c*AMV_CHUNK_WARPS;
           if(m<M){
             #if AMV_CHUNK_WORD32
             #pragma unroll
             #endif
             for(int tile=0;tile<AMV_CHUNK_KT && start+tile<TG;++tile){
               const int t=b*TG+start+tile;
               if(t<T){
                 #if AMV_CHUNK_WORD32
                 const unsigned word=reinterpret_cast<const unsigned*>(P)[(e*((T+3)/4)+t/4)*M+m];
                 const unsigned code=(word>>(8*(t%4)))&255;
                 #else
                 const unsigned code=P[(e*T+t)*M+m];
                 #endif
                 #pragma unroll
                 for(int r=0;r<R;++r){const int n=lane+32*r;
                   const float factor=(e==0?1.0f:e==1?0.25f:e==2?0.0625f:0.015625f);
                   raw[r][c]+=(L[(tile*ENTRY+(code&15))*PAD+n]
                                +L[(tile*ENTRY+16+(code>>4))*PAD+n])*factor;
                 }
               }
             }
           }
         }
       }
     }
     __syncthreads(); // table is no longer read; safe to overwrite next tile
   }
   float total_u[R]={};
   #pragma unroll
   for(int r=0;r<R;++r){const int n=lane+32*r;
     #if AMV_CHUNK_REUSE_U
     #pragma unroll
     for(int w=0;w<AMV_CHUNK_WARPS;++w)total_u[r]+=U[w*PAD+n];
     #else
     total_u[r]=U[n];
     #endif
   }
   if(depth>=1 && depth<=E){
       #pragma unroll
       for(int c=0;c<C;++c){const int m=mbase+c*AMV_CHUNK_WARPS;
         if(m<M){const int si=b*M+m;const float s=S[si],z=A[si];
           float beta=(0.5f-z)*s;
           if(depth>1)beta+=-1.5f*(s*0.25f);
           if(depth>2)beta+=-1.5f*(s*0.0625f);
           if(depth>3)beta+=-1.5f*(s*0.015625f);
           #pragma unroll
           for(int r=0;r<R;++r){const int n=lane+32*r;
             acc[r][c]+=s*raw[r][c]+beta*total_u[r];
           }
         }
       }
   }
   // Synchronize before warp 0 overwrites U for the next QG.
   __syncthreads();
 }
 #pragma unroll
 for(int r=0;r<R;++r){const int n=lane+32*r;
   if(nbase+n<N){
     #pragma unroll
     for(int c=0;c<C;++c){const int m=mbase+c*AMV_CHUNK_WARPS;
       if(m<M)Output[(int(blockIdx.z)*N+nbase+n)*M+m]=acc[r][c];
     }
   }
 }
}
