#include "common.cuh"
// All operands, shared tables, partials and reductions are FP32.
// FACTOR partitions a g-trit index into two small tables without repacking P.
#define GA (GROUP / 2)
#define QA (GA == 1 ? 3 : 9)
#define QB (GROUP-GA == 2 ? 9 : 27)
#define Q (GROUP == 3 ? 27 : (GROUP == 4 ? 81 : 243))
#define ROWS (FACTOR ? QA+QB : Q)
#define ACCS ((NT*MT+127)/128)
static_assert(MT==512 && NT%4==0, "word kernel needs 4 channels/thread and float4 tokens");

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
extern "C" __global__ void vec_lut_word(
    const float* __restrict__ X, const unsigned char* __restrict__ P,
    const float* __restrict__ alpha, float* __restrict__ Y, unsigned long long* cycles,
    int N, int M, int K, int splits) {
    extern __shared__ __align__(16) float table[];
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
        unsigned long long ready=clock64(); c0+=ready-start;
        #pragma unroll
        for (int s=0; s<SG; ++s) {
            if (t0+s<end) {
                const int first=m0+tid*4;
                unsigned int word=0;
                if ((M%4)==0 && ((unsigned long long)P%4)==0 && first+3<M) {
                    word=*reinterpret_cast<const unsigned int*>(P+(long long)(t0+s)*M+first);
                } else {
                    #pragma unroll
                    for (int mi=0;mi<4;++mi)
                        if(first+mi<M) word|=(unsigned int)P[(long long)(t0+s)*M+first+mi]<<(8*mi);
                }
                #pragma unroll
                for (int mi=0; mi<MT/128; ++mi) {
                    int m=first+mi;
                    if (m<M) {
                        // Decode one packed byte once, reuse it across every
                        // token accumulator owned by this thread.
                        int code=(word>>(mi*8))&255;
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

        unsigned long long done=clock64(); c1+=done-ready;
        __syncthreads(); c2+=clock64()-done;
    }
    if(tid==0) {
        long long z=((long long)blockIdx.z*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
        cycles[z*3]=c0; cycles[z*3+1]=c1; cycles[z*3+2]=c2;
    }
    #pragma unroll
    for (int nt=0; nt<NT; ++nt) {
        int n=n0+nt, m=m0+tid*4;
        if(n<N) {
            if(M%4==0 && m+3<M) {
                float4 v=make_float4(acc[nt*4],acc[nt*4+1],acc[nt*4+2],acc[nt*4+3]);
                if(splits==1 && alpha) {
                    float4 a=make_float4(alpha[m],alpha[m+1],alpha[m+2],alpha[m+3]);
                    v.x*=a.x; v.y*=a.y; v.z*=a.z; v.w*=a.w;
                }
                *reinterpret_cast<float4*>(Y+((long long)blockIdx.z*N+n)*M+m)=v;
            } else {
                #pragma unroll
                for(int mi=0;mi<4;++mi) if(m+mi<M)
                    Y[((long long)blockIdx.z*N+n)*M+m+mi]=(splits==1 && alpha)
                         ? acc[nt*4+mi]*alpha[m+mi] : acc[nt*4+mi];
            }
        }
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
