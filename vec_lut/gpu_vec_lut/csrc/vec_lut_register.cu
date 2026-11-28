#include "common.cuh"
#define GA (GROUP/2)
#define QA (GA==1 ? 3 : 9)
#define QB (GROUP-GA==2 ? 9 : 27)
#define Q (GROUP==3 ? 27 : (GROUP==4 ? 81 : 243))
#define NT (4*RN)
#define MT (128*MC)
// Warp-distributed compact tables: two register values per token/lane.
// All lanes execute every shuffle, including invalid output channels.
extern "C" __global__ void vec_lut_register(
    const float* __restrict__ X,const float* __restrict__ L,
    const unsigned char* __restrict__ P,const float* __restrict__ alpha,
    float* __restrict__ Y,int N,int M,int K,int splits) {
    int tid=threadIdx.x,lane=tid%32,n0=blockIdx.y*NT,first=blockIdx.x*MT+tid*MC;
    int G=(K+GROUP-1)/GROUP,chunk=(G+splits-1)/splits;
    int begin=blockIdx.z*chunk,end=min(begin+chunk,G);
    float acc[NT*MC]={};
    for(int t=begin;t<end;++t) {
        float a[NT],b[NT];
        #pragma unroll
        for(int nt=0;nt<NT;++nt) {
#if PREBUILT
            long long base=((long long)t*((N+NT-1)/NT)+blockIdx.y)*(QA+QB)*NT;
            a[nt]=lane<QA ? L[base+lane*NT+nt]:0.f;
            b[nt]=lane<QB ? L[base+(QA+lane)*NT+nt]:0.f;
#else
            int k=t*GROUP+lane;
            float x=lane<GROUP && k<K && n0+nt<N ? X[(long long)(n0+nt)*K+k]:0.f;
            float va=0.f,vb=0.f; int da=lane,db=lane;
            #pragma unroll
            for(int j=0;j<GA;++j) {
                va=signed_add(va,__shfl_sync(0xffffffff,x,j),da%3); da/=3;
            }
            #pragma unroll
            for(int j=GA;j<GROUP;++j) {
                vb=signed_add(vb,__shfl_sync(0xffffffff,x,j),db%3); db/=3;
            }
            a[nt]=va;b[nt]=vb;
#endif
        }
        #pragma unroll
        for(int mw=0;mw<MC;mw+=4) {
            unsigned int word=0;
            if(M%4==0 && (unsigned long long)P%4==0 && first+mw+3<M)
                word=*reinterpret_cast<const unsigned int*>(P+(long long)t*M+first+mw);
            else {
                #pragma unroll
                for(int j=0;j<4;++j) if(first+mw+j<M)
                    word|=(unsigned int)P[(long long)t*M+first+mw+j]<<(8*j);
            }
            #pragma unroll
            for(int j=0;j<4;++j) {
                int code=(word>>(8*j))&255,safe=code<Q?code:0;
                int ia=safe%QA,ib=safe/QA;
                #pragma unroll
                for(int nt=0;nt<NT;++nt) {
                    float v=__shfl_sync(0xffffffff,a[nt],ia)+__shfl_sync(0xffffffff,b[nt],ib);
                    acc[nt*MC+mw+j]+=code<Q ? v:__int_as_float(0x7fffffff);
                }
            }
        }
    }
    #pragma unroll
    for(int nt=0;nt<NT;++nt) if(n0+nt<N) {
        #pragma unroll
        for(int j=0;j<MC;j+=4) {
            int m=first+j,ai=nt*MC+j;
            long long base=((long long)blockIdx.z*N+n0+nt)*M+m;
            if(M%4==0 && m+3<M) {
                float4 v=make_float4(acc[ai],acc[ai+1],acc[ai+2],acc[ai+3]);
                if(splits==1 && alpha) {
                    v.x*=alpha[m];v.y*=alpha[m+1];v.z*=alpha[m+2];v.w*=alpha[m+3];
                }
                *reinterpret_cast<float4*>(Y+base)=v;
            } else {
                #pragma unroll
                for(int b=0;b<4;++b) if(m+b<M)
                    Y[base+b]=acc[ai+b]*(splits==1 && alpha ? alpha[m+b]:1.f);
            }
        }
    }
}
