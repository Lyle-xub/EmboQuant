#include "common.cuh"
extern "C" __global__ void build_global_lut(
    const float* X, float* L, int N, int K, int g) {
    long long offset = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int Q = pow3(g), G = (K + g - 1) / g;
    if (offset >= (long long)G * Q * N) return;
    int n = offset % N, code = (offset / N) % Q, t = offset / ((long long)N * Q);
    float acc = 0.0f;
    for (int j = 0; j < g; ++j) {
        int k = t * g + j;
        if (k < K) acc = signed_add(acc, X[(long long)n * K + k], code % 3);
        code /= 3;
    }
    L[offset] = acc;
}
