#include "common.cuh"
extern "C" __global__ void lookup_global_lut(
    const float* L, const unsigned char* P, const float* alpha, float* Y,
    int N, int M, int G, int g) {
    long long offset = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (offset >= (long long)N * M) return;
    int n = offset % N, m = offset / N, Q = pow3(g);
    float acc = 0.0f;
    for (int t = 0; t < G; ++t) {
        int code = P[(long long)t * M + m];
        if (code >= Q) { Y[(long long)n * M + m] = __int_as_float(0x7fffffff); return; }
        acc += L[((long long)t * Q + code) * N + n];
    }
    Y[(long long)n * M + m] = alpha ? acc * alpha[m] : acc;
}
