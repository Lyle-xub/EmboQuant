#include "common.cuh"

// P3 baseline: four warps, one token per lane, four channels per warp.
// All threads (including token/channel tails) execute both barriers.
extern "C" __global__ void fused_v1(
    const float* XT, const unsigned char* P, const float* alpha, float* YT,
    int N, int M, int K, int g) {
    extern __shared__ float lut[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int n = blockIdx.y * 32 + lane, m0 = blockIdx.x * 16 + warp;
    const int Q = pow3(g), G = (K + g - 1) / g;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int t = 0; t < G; ++t) {
        for (int i = warp; i < Q; i += 4) {
            float value = 0.f;
            int code = i;
            for (int j = 0; j < g; ++j) {
                int k = t * g + j;
                float x = n < N && k < K ? XT[(long long)k * N + n] : 0.f;
                value = signed_add(value, x, code % 3);
                code /= 3;
            }
            lut[i * 32 + lane] = value;
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int m = m0 + r * 4;
            if (m < M) {
                int code = P[(long long)t * M + m];
                acc[r] += code < Q ? lut[code * 32 + lane] : __int_as_float(0x7fffffff);
            }
        }
        __syncthreads(); // no reader can see the next group's partially built table
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int m = m0 + r * 4;
        if (n < N && m < M)
            YT[(long long)m * N + n] = alpha ? acc[r] * alpha[m] : acc[r];
    }
}
