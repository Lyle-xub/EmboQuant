#include "common.cuh"

extern "C" __global__ void direct_naive(
    const float* X, const unsigned char* P, const float* alpha, float* Y,
    int N, int M, int K, int g) {
    long long offset = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (offset >= (long long)N * M) return;
    int m = offset % M, n = offset / M;
    float acc = 0.0f;
    for (int t = 0; t < (K + g - 1) / g; ++t) {
        int code = P[(long long)t * M + m];
        if (code >= pow3(g)) { Y[offset] = __int_as_float(0x7fffffff); return; }
        for (int j = 0; j < g; ++j) {
            int k = t * g + j;
            if (k < K) acc = signed_add(acc, X[(long long)n * K + k], code % 3);
            code /= 3;
        }
    }
    Y[offset] = alpha ? acc * alpha[m] : acc;
}
