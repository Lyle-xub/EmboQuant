#include "common.cuh"
// All operands, shared tables, partials and reductions are FP32.
// FACTOR partitions a g-trit index into two small tables without repacking P.
#define GA (GROUP / 2)
#define QA (GA == 1 ? 3 : 9)
#define QB (GROUP-GA == 2 ? 9 : 27)
#define Q (GROUP == 3 ? 27 : (GROUP == 4 ? 81 : 243))
#define ROWS (FACTOR ? QA+QB : Q)
#define ACCS ((NT*MT+127)/128)

__device__ __forceinline__ float select_trit(float x, int digit) {
    return digit == 1 ? 0.f : (digit == 0 ? -x : x);
}
__device__ __forceinline__ int lut_offset(int s, int i, int n) {
#if CHANNEL_LANES
    return (s*NT+n)*ROWS+i;
#else
    return (s*ROWS+i)*NT+n;
#endif
}
extern "C" __global__ void vec_lut_v2(
    const float* X, const unsigned char* P, const float* alpha, float* Y, unsigned long long* cycles,
    int N, int M, int K, int splits) {
    extern __shared__ float table[];
    const int tid=threadIdx.x, n0=blockIdx.y*NT, m0=blockIdx.x*MT;
    const int G=(K+GROUP-1)/GROUP, chunk=(G+splits-1)/splits;
    const int begin=blockIdx.z*chunk, end=min(begin+chunk,G);
    float acc[ACCS]={}; unsigned long long c0=0,c1=0,c2=0;
    for (int t0=begin; t0<end; t0+=SG) {
        unsigned long long start=clock64();
#if WARP_BUILDER
        // A warp cooperatively loads g adjacent activations once, then broadcasts
        // them from registers. Both sub-tables have <=27 rows, so one lane/row.
        int lane=tid%32, warp=tid/32;
        for (int z=warp; z<SG*NT; z+=4) {
            int s=z/NT, nt=z%NT, k=(t0+s)*GROUP+lane;
            float loaded=(lane<GROUP && n0+nt<N && t0+s<end && k<K)
                         ? X[(long long)(n0+nt)*K+k] : 0.f;
            float a=0.f,b=0.f;
            int da=lane,db=lane;
            #pragma unroll
            for (int j=0; j<GA; ++j) {
                float x=__shfl_sync(0xffffffff,loaded,j);
                a+=select_trit(x,da%3); da/=3;
            }
            #pragma unroll
            for (int j=GA; j<GROUP; ++j) {
                float x=__shfl_sync(0xffffffff,loaded,j);
                b+=select_trit(x,db%3); db/=3;
            }
            if (lane<QA) table[lut_offset(s,lane,nt)]=a;
            if (lane<QB) table[lut_offset(s,QA+lane,nt)]=b;
        }
#else
        for (int z=tid; z<SG*ROWS*NT; z+=128) {
#if CHANNEL_LANES
            int s=z/(ROWS*NT), nt=(z/ROWS)%NT, i=z%ROWS;
#else
            int s=z/(ROWS*NT), nt=z%NT, i=(z/NT)%ROWS;
#endif
            int code=i, start=0, count=GROUP;
#if FACTOR
            if (i<QA) {count=GA;}
            else {code=i-QA; start=GA; count=GROUP-GA;}
#endif
            float v=0.f;
            #pragma unroll
            for (int j=0; j<GROUP; ++j) {
                if (j<count) {
                    int k=(t0+s)*GROUP+start+j;
                    float x=(n0+nt<N && t0+s<end && k<K) ? X[(long long)(n0+nt)*K+k] : 0.f;
                    v += select_trit(x,code%3);
                    code/=3;
                }
            }
            table[z]=v;
        }
#endif
        __syncthreads();
        unsigned long long ready=clock64(); c0+=ready-start;
        #pragma unroll
        for (int r=0; r<ACCS; ++r) {
            int linear=tid+r*128;
#if CHANNEL_LANES
            int nt=linear/MT, m=m0+linear%MT;
#else
            int nt=linear%NT, m=m0+linear/NT;
#endif
            if (linear<NT*MT && n0+nt<N && m<M) {
                #pragma unroll
                for (int s=0; s<SG; ++s) {
                    if (t0+s<end) {
                        int code=P[(long long)(t0+s)*M+m];
                        float v;
                        if (code>=Q) v=__int_as_float(0x7fffffff);
#if FACTOR
                        else v=table[lut_offset(s,code%QA,nt)]+table[lut_offset(s,QA+code/QA,nt)];
#else
                        else v=table[lut_offset(s,code,nt)];
#endif
                        acc[r]+=v;
                    }
                }
            }
        }
        unsigned long long done=clock64(); c1+=done-ready;
        __syncthreads(); c2+=clock64()-done;
    }
    if(tid==0) {
        long long z=((long long)blockIdx.z*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
        cycles[z*3]=c0; cycles[z*3+1]=c1; cycles[z*3+2]=c2;
    }
    #pragma unroll
    for (int r=0; r<ACCS; ++r) {
        int linear=tid+r*128;
#if CHANNEL_LANES
        int n=n0+linear/MT, m=m0+linear%MT;
#else
        int n=n0+linear%NT, m=m0+linear/NT;
#endif
        if (linear<NT*MT && n<N && m<M)
            Y[((long long)blockIdx.z*N+n)*M+m]=(splits==1 && alpha) ? acc[r]*alpha[m] : acc[r];
    }
}

// Fixed-order reduction: no atomics, alpha is applied once after the final sum.
extern "C" __global__ void reduce_split(
    const float* partial, const float* alpha, float* Y, int N, int M, int splits) {
    int z=blockIdx.x*blockDim.x+threadIdx.x;
    if (z>=N*M) return;
    float v=0.f;
    for (int s=0; s<splits; ++s) v+=partial[(long long)s*N*M+z];
    Y[z]=alpha ? v*alpha[z%M] : v;
}


