#include "common.cuh"
// 128 adjacent channels/CTA; one decoded weight reused across four tokens.
// Unlike naive, adjacent lanes load adjacent packed bytes. No LUT or shared table.
extern "C" __global__ void direct_tiled(
    const float* X, const unsigned char* P, const float* alpha, float* Y,
    int N, int M, int K) {
    int m = blockIdx.x * 128 + threadIdx.x, n0 = blockIdx.y * 4;
    if (m >= M) return;
    float acc[4] = {};
    for (int t = 0; t < (K + GROUP - 1) / GROUP; ++t) {
        int code = P[(long long)t * M + m];
        if (code >= pow3(GROUP)) {
            for (int r = 0; r < 4; ++r)
                if (n0 + r < N) Y[(long long)(n0 + r) * M + m] = __int_as_float(0x7fffffff);
            return;
        }
        #pragma unroll
        for (int j = 0; j < GROUP; ++j) {
            int k = t * GROUP + j, digit = code % 3;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (n0 + r < N && k < K)
                    acc[r] = signed_add(acc[r], X[(long long)(n0 + r) * K + k], digit);
            }
            code /= 3;
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        if (n0 + r < N) Y[(long long)(n0 + r) * M + m] = alpha ? acc[r] * alpha[m] : acc[r];
}
