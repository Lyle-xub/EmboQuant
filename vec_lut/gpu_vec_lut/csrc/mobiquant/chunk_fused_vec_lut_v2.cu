// EXPERIMENTAL second design: fused streamed factorized LUT in Shared Memory.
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
#ifndef AMV_CHUNK_SLICE_UNROLL
#define AMV_CHUNK_SLICE_UNROLL 1
#endif
#ifndef AMV_CHUNK_EMT
#define AMV_CHUNK_EMT 0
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
   float raw[4][R][C]={};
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
         #pragma unroll
         for(int ix=0;ix<16;++ix){
           L[(tile*ENTRY+ix)*PAD+n]=float(ix&3)*x0+float(ix>>2)*x1;
           L[(tile*ENTRY+16+ix)*PAD+n]=float(ix&3)*x2+float(ix>>2)*x3;
         }
       }
     }
     __syncthreads();
     if(depth>=1 && depth<=E){
       #if AMV_CHUNK_SLICE_UNROLL
       #pragma unroll
       for(int e=0;e<4;++e)if(e<depth){
       #else
       for(int e=0;e<depth;++e){
       #endif
         #pragma unroll
         for(int c=0;c<C;++c){const int m=mbase+c*AMV_CHUNK_WARPS;
           if(m<M){
             for(int tile=0;tile<AMV_CHUNK_KT && start+tile<TG;++tile){
               const int t=b*TG+start+tile;
               if(t<T){
                 #if AMV_CHUNK_EMT
                 const unsigned code=P[(e*M+m)*T+t];
                 #else
                 const unsigned code=P[(e*T+t)*M+m];
                 #endif
                 #pragma unroll
                 for(int r=0;r<R;++r){const int n=lane+32*r;
                   raw[e][r][c]+=L[(tile*ENTRY+(code&15))*PAD+n]
                                +L[(tile*ENTRY+16+(code>>4))*PAD+n];
                 }
               }
             }
           }
         }
       }
     }
     __syncthreads(); // table is no longer read; safe to overwrite next tile
   }
   if(depth>=1 && depth<=E){
     #if AMV_CHUNK_SLICE_UNROLL
       #pragma unroll
       for(int e=0;e<4;++e)if(e<depth){
       #else
       for(int e=0;e<depth;++e){
       #endif
       #pragma unroll
       for(int c=0;c<C;++c){const int m=mbase+c*AMV_CHUNK_WARPS;
         if(m<M){const int si=(e*M+m)*B+b;const float s=S[si],a=A[si];
           #pragma unroll
           for(int r=0;r<R;++r){const int n=lane+32*r;
             acc[r][c]+=s*raw[e][r][c]+a*U[n];
           }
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
