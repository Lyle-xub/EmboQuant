#include "common.cuh"
// Same uint8 [ceil(K/g), M] weights as every LUT implementation. No table.
extern "C" __global__ void direct_split(
    const float* X, const unsigned char* P, const float* alpha, float* Y,
    int N, int M, int K, int splits) {
    int m=blockIdx.x*128+threadIdx.x, n0=blockIdx.y*DN;
    if (m>=M) return;
    int G=(K+GROUP-1)/GROUP, chunk=(G+splits-1)/splits;
    int end=min((int)(blockIdx.z+1)*chunk,G);
    float acc[DN]={};
    for (int t=blockIdx.z*chunk; t<end; ++t) {
        int code=P[(long long)t*M+m];
        #pragma unroll
        for (int j=0; j<GROUP; ++j) {
            int d=code%3, k=t*GROUP+j;
            code/=3;
            #pragma unroll
            for (int r=0; r<DN; ++r) {
                float x=(n0+r<N && k<K) ? X[(long long)(n0+r)*K+k] : 0.f;
                acc[r]+=d==1 ? 0.f : (d==0 ? -x : x);
            }
        }
    }
    #pragma unroll
    for (int r=0; r<DN; ++r)
        if (n0+r<N)
            Y[((long long)blockIdx.z*N+n0+r)*M+m]=(splits==1 && alpha) ? acc[r]*alpha[m] : acc[r];
}
