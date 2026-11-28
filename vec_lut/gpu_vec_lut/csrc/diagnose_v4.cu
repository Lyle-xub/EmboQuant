#include "common.cuh"
// A 2-D lane tile: LN lanes share the same packed channels across token vectors.
// MC adjacent channels/thread; RN four-token vectors/thread. All values FP32.
#define GA (GROUP/2)
#define QA (GA==1 ? 3 : 9)
#define QB (GROUP-GA==2 ? 9 : 27)
#define Q (GROUP==3 ? 27 : (GROUP==4 ? 81 : 243))
#define ROWS (SYMMETRIC ? (Q+1)/2 : QA+QB)
#define NT (LN*4*RN)
#define MT (128/LN*MC)
#define COPIES (REPLICAS ? REPLICAS : 1)
static_assert((MC==1 || MC==2 || MC%4==0) && LN<=32, "supported channel and warp groups");

__device__ __forceinline__ float trit_value(float x,int d) {
    return d==1 ? 0.f : (d==0 ? -x : x);
}
__device__ __forceinline__ int offset(int s,int row,int n) {
#if REPLICAS
    return ((s*NT+n)*ROWS+row)*REPLICAS+threadIdx.x%REPLICAS;
#elif VECTOR_MAJOR
    return ((s*(NT/4)+n/4)*ROWS+row)*4+n%4;
#else
    return (s*ROWS+row)*NT+n;
#endif
}

#if PIPELINE
__device__ __forceinline__ void prefetch(float* table,const float* L,int t0,int end,int N) {
    for(int z=threadIdx.x*4;z<SG*ROWS*NT;z+=128*4) {
        int s=z/(ROWS*NT),i=z%(ROWS*NT),valid=t0+s<end ? 16:0;
        const float* src=L+((long long)(valid ? t0+s:t0)*((N+NT-1)/NT)+blockIdx.y)*ROWS*NT+i;
        unsigned int dst=(unsigned int)__cvta_generic_to_shared(table+z);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(dst),"l"(src),"r"(valid));
    }
    asm volatile("cp.async.commit_group;");
}
#endif

// One table per activation group/token tile, shared by all M CTAs. It is
// regenerated for every inference, never cached across changing activations.
extern "C" __global__ void build_compact(
    const float* __restrict__ X,float* __restrict__ L,int N,int K) {
    int z=blockIdx.x*blockDim.x+threadIdx.x;
    int ntiles=(N+NT-1)/NT,G=(K+GROUP-1)/GROUP;
    if(z>=G*ntiles*ROWS*NT) return;
    int n=(z/(ROWS*NT)%ntiles)*NT+(VECTOR_MAJOR ? z/(ROWS*4)%(NT/4)*4+z%4:z%NT);
    int i=VECTOR_MAJOR ? z/4%ROWS:z/NT%ROWS,t=z/(ntiles*ROWS*NT);
    int code=SYMMETRIC ? i:(i<QA ? i:i-QA);
    int start=SYMMETRIC ? 0:(i<QA ? 0:GA),count=SYMMETRIC ? GROUP:(i<QA ? GA:GROUP-GA);
    float v=0.f;
    #pragma unroll
    for(int j=0;j<GROUP;++j) if(j<count) {
        int k=t*GROUP+start+j;
        float x=n<N && k<K ? X[(long long)n*K+k]:0.f;
        v+=trit_value(x,code%3); code/=3;
    }
    L[z]=v;
}

// One warp builds a four-token vector block. Activation loads and ternary
// decoding are reused across its float4 stores; global output is coalesced.
extern "C" __global__ void build_compact_vector(
    const float* __restrict__ X,float* __restrict__ L,int N,int K) {
    int lane=threadIdx.x%32,z=blockIdx.x*4+threadIdx.x/32;
    int nv=((N+NT-1)/NT)*(NT/4),G=(K+GROUP-1)/GROUP;
    if(z>=G*nv) return; // Entire warp exits; all remaining masks are full.
    int n0=(z%nv)*4,t=z/nv,k=t*GROUP+lane;
    float av[4],bv[4];
    #pragma unroll
    for(int nt=0;nt<4;++nt) {
        float x=lane<GROUP && k<K && n0+nt<N ? X[(long long)(n0+nt)*K+k]:0.f;
        float a=0.f,b=0.f;int da=lane,db=lane;
        #pragma unroll
        for(int j=0;j<GA;++j) {a+=trit_value(__shfl_sync(0xffffffff,x,j),da%3);da/=3;}
        #pragma unroll
        for(int j=GA;j<GROUP;++j) {b+=trit_value(__shfl_sync(0xffffffff,x,j),db%3);db/=3;}
        av[nt]=a;bv[nt]=b;
    }
    long long base=(long long)z*(QA+QB)*4;
    if(lane<QA) *reinterpret_cast<float4*>(L+base+lane*4)=make_float4(av[0],av[1],av[2],av[3]);
    if(lane<QB) *reinterpret_cast<float4*>(L+base+(QA+lane)*4)=make_float4(bv[0],bv[1],bv[2],bv[3]);
}

extern "C" __global__ void vec_lut_v4(
    const float* __restrict__ X,const float* __restrict__ L,
    const unsigned char* __restrict__ P,const float* __restrict__ alpha,
    float* __restrict__ Y,unsigned long long* cycles,int N,int M,int K,int splits) {
    extern __shared__ __align__(16) float storage[];
    float* table=storage;
    int tid=threadIdx.x,n0=blockIdx.y*NT,m0=blockIdx.x*MT;
    int G=(K+GROUP-1)/GROUP,chunk=(G+splits-1)/splits;
    int begin=blockIdx.z*chunk,end=min(begin+chunk,G);
    int first=m0+(tid/LN)*MC,ntlane=(tid%LN)*4;
    float acc[RN*4*MC]={}; unsigned long long c0=0,c1=0,c2=0;
#if PIPELINE
    if(begin<end) prefetch(storage,L,begin,end,N);
#endif
    for(int t0=begin;t0<end;t0+=SG) {
        unsigned long long start=clock64();
#if PIPELINE
        table=storage+(((t0-begin)/SG)%2)*SG*ROWS*NT;
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if(t0+SG<end) prefetch(storage+(1-((t0-begin)/SG)%2)*SG*ROWS*NT,L,t0+SG,end,N);
#elif PREBUILT
        for(int z=tid;z<SG*ROWS*NT*COPIES;z+=128) {
            int s=z/(ROWS*NT*COPIES);
            int i=REPLICAS ? ((z/COPIES)%ROWS)*NT+(z/(COPIES*ROWS))%NT:z%(ROWS*NT);
            table[z]=t0+s<end
                ? L[((long long)(t0+s)*((N+NT-1)/NT)+blockIdx.y)*ROWS*NT+i]:0.f;
        }
#elif WARP_BUILDER && !REPLICAS
        int lane=tid%32,warp=tid/32;
        for(int z=warp;z<SG*NT;z+=4) {
            int s=z/NT,nt=z%NT,k=(t0+s)*GROUP+lane;
            float loaded=lane<GROUP && n0+nt<N && t0+s<end && k<K
                ? X[(long long)(n0+nt)*K+k]:0.f;
#if SYMMETRIC
            float xs[GROUP];
            #pragma unroll
            for(int j=0;j<GROUP;++j) xs[j]=__shfl_sync(0xffffffff,loaded,j);
            #pragma unroll
            for(int row=0;row<(ROWS+31)/32;++row) {
                int code=lane+32*row,d=code;float v=0.f;
                #pragma unroll
                for(int j=0;j<GROUP;++j) {v+=trit_value(xs[j],d%3);d/=3;}
                if(code<ROWS) table[offset(s,code,nt)]=v;
            }
#else
            float a=0.f,b=0.f;
            int da=lane,db=lane;
            #pragma unroll
            for(int j=0;j<GA;++j) {
                a+=trit_value(__shfl_sync(0xffffffff,loaded,j),da%3); da/=3;
            }
            #pragma unroll
            for(int j=GA;j<GROUP;++j) {
                b+=trit_value(__shfl_sync(0xffffffff,loaded,j),db%3); db/=3;
            }
            if(lane<QA) table[offset(s,lane,nt)]=a;
            if(lane<QB) table[offset(s,QA+lane,nt)]=b;
#endif
        }
#else
        for(int z=tid;z<SG*ROWS*NT*COPIES;z+=128) {
            int s=z/(ROWS*NT*COPIES),nt=REPLICAS ? z/(COPIES*ROWS)%NT:
                (VECTOR_MAJOR ? z/(ROWS*4)%(NT/4)*4+z%4:z%NT);
            int i=REPLICAS ? z/COPIES%ROWS:(VECTOR_MAJOR ? z/4%ROWS:z/NT%ROWS);
            int code=SYMMETRIC ? i:(i<QA ? i:i-QA);
            int start=SYMMETRIC ? 0:(i<QA ? 0:GA),count=SYMMETRIC ? GROUP:(i<QA ? GA:GROUP-GA);
            float v=0.f;
            #pragma unroll
            for(int j=0;j<GROUP;++j) if(j<count) {
                int k=(t0+s)*GROUP+start+j;
                float x=n0+nt<N && t0+s<end && k<K ? X[(long long)(n0+nt)*K+k]:0.f;
                v+=trit_value(x,code%3); code/=3;
            }
            table[z]=v;
        }
#endif
#if !PIPELINE
        __syncthreads();
#endif
        unsigned long long ready=clock64(); c0+=ready-start;
        #pragma unroll
        for(int s=0;s<SG;++s) if(t0+s<end) {
            #pragma unroll
            for(int mw=0;mw<MC;mw+=4) {
                unsigned int word=0;
                if(MC>=4 && M%4==0 && (unsigned long long)P%4==0 && first+mw+3<M)
                    word=*reinterpret_cast<const unsigned int*>(P+(long long)(t0+s)*M+first+mw);
                else {
                    #pragma unroll
                    for(int b=0;b<(MC<4?MC:4);++b) if(first+mw+b<M)
                        word|=(unsigned int)P[(long long)(t0+s)*M+first+mw+b]<<(b*8);
                }
                #pragma unroll
                for(int b=0;b<(MC<4?MC:4);++b) if(first+mw+b<M) {
                    int code=(word>>(8*b))&255,safe=code<Q ? code:0;
                    int ia=SYMMETRIC ? min(safe,Q-1-safe):safe%QA,ib=QA+safe/QA,mi=mw+b;
                    #pragma unroll
                    for(int r=0;r<RN;++r) {
                        int nt=ntlane+r*LN*4;
#if REPLICAS
                        float4 a=make_float4(table[offset(s,ia,nt)],table[offset(s,ia,nt+1)],
                                            table[offset(s,ia,nt+2)],table[offset(s,ia,nt+3)]);
#else
                        float4 a=*reinterpret_cast<const float4*>(table+offset(s,ia,nt));
#endif
#if SYMMETRIC
                        if(safe>=ROWS) {a.x=-a.x;a.y=-a.y;a.z=-a.z;a.w=-a.w;}
                        if(code>=Q) a=make_float4(__int_as_float(0x7fffffff),__int_as_float(0x7fffffff),
                                                 __int_as_float(0x7fffffff),__int_as_float(0x7fffffff));
                        acc[(r*4+0)*MC+mi]+=a.x;
                        acc[(r*4+1)*MC+mi]+=a.y;
                        acc[(r*4+2)*MC+mi]+=a.z;
                        acc[(r*4+3)*MC+mi]+=a.w;
#else
#if REPLICAS
                        float4 bb=make_float4(table[offset(s,ib,nt)],table[offset(s,ib,nt+1)],
                                             table[offset(s,ib,nt+2)],table[offset(s,ib,nt+3)]);
#else
                        float4 bb=*reinterpret_cast<const float4*>(table+offset(s,ib,nt));
#endif
                        if(code>=Q) a=bb=make_float4(__int_as_float(0x7fffffff),__int_as_float(0x7fffffff),
                                                    __int_as_float(0x7fffffff),__int_as_float(0x7fffffff));
                        acc[(r*4+0)*MC+mi]+=a.x+bb.x;
                        acc[(r*4+1)*MC+mi]+=a.y+bb.y;
                        acc[(r*4+2)*MC+mi]+=a.z+bb.z;
                        acc[(r*4+3)*MC+mi]+=a.w+bb.w;
#endif
                    }
                }
            }
        }
        unsigned long long done=clock64(); c1+=done-ready;
#if !PIPELINE
        __syncthreads();
#endif
        c2+=clock64()-done;
    }
    if(tid==0) {
        long long z=((long long)blockIdx.z*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
        cycles[z*3]=c0;cycles[z*3+1]=c1;cycles[z*3+2]=c2;
    }
    #pragma unroll
    for(int r=0;r<RN;++r) {
        #pragma unroll
        for(int j=0;j<4;++j) {
            int n=n0+ntlane+r*LN*4+j;
            if(n<N) {
                #pragma unroll
                for(int mi=0;mi<MC;mi+=4) {
                    int m=first+mi,ai=(r*4+j)*MC+mi;
                    if(MC>=4 && M%4==0 && m+3<M) {
                        float4 v=make_float4(acc[ai],acc[ai+1],acc[ai+2],acc[ai+3]);
                        if(splits==1 && alpha) {
                            v.x*=alpha[m];v.y*=alpha[m+1];v.z*=alpha[m+2];v.w*=alpha[m+3];
                        }
                        *reinterpret_cast<float4*>(Y+((long long)blockIdx.z*N+n)*M+m)=v;
                    } else {
                        #pragma unroll
                        for(int b=0;b<(MC<4?MC:4);++b) if(m+b<M)
                            Y[((long long)blockIdx.z*N+n)*M+m+b]=(splits==1 && alpha)
                                 ? acc[ai+b]*alpha[m+b]:acc[ai+b];
                    }
                }
            }
        }
    }
}
