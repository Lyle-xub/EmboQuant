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
#if !VECTOR_LUT
    return (s*NT+n)*ROWS+i;
#else
    return (s*ROWS+i)*NT+n;
#endif
}
extern "C" __global__ void vec_lut_vector(
    const float* __restrict__ X, const unsigned char* __restrict__ P,
    const float* __restrict__ alpha, float* __restrict__ Y,
    int N, int M, int K, int splits) {
    extern __shared__ __align__(16) float table[];
    const int tid=threadIdx.x, n0=blockIdx.y*NT, m0=blockIdx.x*MT;
    const int G=(K+GROUP-1)/GROUP, chunk=(G+splits-1)/splits;
    const int begin=blockIdx.z*chunk, end=min(begin+chunk,G);
    float acc[ACCS]={};
    for (int t0=begin; t0<end; t0+=SG) {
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
#if !VECTOR_LUT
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
        #pragma unroll
        for (int s=0; s<SG; ++s) {
            if (t0+s<end) {
                #pragma unroll
                for (int mi=0; mi<MT/128; ++mi) {
                    int m=m0+tid+mi*128;
                    if (m<M) {
                        // Decode one packed byte once, reuse it across every
                        // token accumulator owned by this thread.
                        int code=P[(long long)(t0+s)*M+m];
                        int safe_code=code<Q ? code : 0;
                        int ia=safe_code%QA, ib=QA+safe_code/QA;
                        #pragma unroll
                        for (int nt=0; nt<NT; nt+=4) {
#if VECTOR_LUT
                            // Aligned 128-bit shared reads, four FP32 tokens.
                            // All padded table entries are initialized by builder.
                            float4 a=*reinterpret_cast<float4*>(table+lut_offset(s,ia,nt));
                            float4 b=*reinterpret_cast<float4*>(table+lut_offset(s,ib,nt));
                            if(code>=Q) a=b=make_float4(__int_as_float(0x7fffffff),__int_as_float(0x7fffffff),
                                                       __int_as_float(0x7fffffff),__int_as_float(0x7fffffff));
                            acc[(nt+0)*(MT/128)+mi]+=a.x+b.x;
                            acc[(nt+1)*(MT/128)+mi]+=a.y+b.y;
                            acc[(nt+2)*(MT/128)+mi]+=a.z+b.z;
                            acc[(nt+3)*(MT/128)+mi]+=a.w+b.w;
#else
                            #pragma unroll
                            for(int j=nt;j<nt+4;++j)
                            if (n0+j<N) {
                                float v=code>=Q ? __int_as_float(0x7fffffff)
                                    : table[lut_offset(s,ia,j)]+table[lut_offset(s,ib,j)];
                                acc[j*(MT/128)+mi]+=v;
                            }
#endif
                        }
                    }
                }
            }
        }
        __syncthreads();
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
