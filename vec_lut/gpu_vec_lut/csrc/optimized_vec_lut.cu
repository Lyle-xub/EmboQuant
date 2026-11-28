#include "common.cuh"
// Compile-time ablation parameters supplied by NVRTC; all variants share this body.
// No fast-math: FP32 input and accumulation; HALF_LUT explicitly rounds only storage.
#define Q (GROUP == 3 ? 27 : (GROUP == 4 ? 81 : 243))
#define ACCS ((NT * MT + 127) / 128)

__device__ __forceinline__ float table_load(const unsigned char* buf, int i) {
#if HALF_LUT
    unsigned short h = ((const unsigned short*)buf)[i];
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(h));
    return value;
#else
    return ((const float*)buf)[i];
#endif
}
__device__ __forceinline__ void table_store(unsigned char* buf, int i, float value) {
#if HALF_LUT
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(value));
    ((unsigned short*)buf)[i] = h;
#else
    ((float*)buf)[i] = value;
#endif
}

extern "C" __global__ void fused_optimized(
    const float* X, const unsigned char* P, const float* alpha, float* Y,
#if DIAGNOSTIC
    unsigned long long* cycles,
#endif
    int N, int M, int K) {
    extern __shared__ __align__(16) unsigned char buf[];
    const int tid = threadIdx.x, token = tid % NT, subgroup = tid / NT;
    const int n = blockIdx.y * NT + token, m0 = blockIdx.x * MT;
    const int G = (K + GROUP - 1) / GROUP;
    float acc[ACCS] = {};
#if DIAGNOSTIC
    unsigned long long build_cycles = 0, lookup_cycles = 0, reuse_cycles = 0;
#endif
#if ROW_MAJOR
    float* stage = (float*)(buf + S * Q * NT * (HALF_LUT ? 2 : 4));
#endif
    for (int t0 = 0; t0 < G; t0 += S) {
#if DIAGNOSTIC
        unsigned long long c0 = clock64();
#endif
#if ROW_MAJOR
        // Coalesced segments in the external [N,K] layout; stage as [S*g,NT].
        for (int z = tid; z < NT * S * GROUP; z += 128) {
            int tok = z / (S * GROUP), feature = z % (S * GROUP);
            int nn = blockIdx.y * NT + tok, k = t0 * GROUP + feature;
            stage[feature * NT + tok] = nn < N && k < K ? X[(long long)nn * K + k] : 0.f;
        }
        __syncthreads();
#endif
#if TOPO
        for (int z = tid; z < S * NT; z += 128)
            table_store(buf, (z / NT) * Q * NT + z % NT, 0.f);
        __syncthreads();
        int width = 1;
        #pragma unroll
        for (int j = 0; j < GROUP; ++j) {
            // Preserve the old slice until every dependent upper slice has read it.
            for (int z = tid; z < S * width * NT; z += 128) {
                int s = z / (width * NT), i = (z / NT) % width, tok = z % NT;
                int nn = blockIdx.y * NT + tok, k = (t0 + s) * GROUP + j;
#if ROW_MAJOR
                float x = stage[(s * GROUP + j) * NT + tok];
#else
                float x = nn < N && k < K ? X[(long long)k * N + nn] : 0.f;
#endif
                float old = table_load(buf, (s * Q + i) * NT + tok);
                table_store(buf, (s * Q + width + i) * NT + tok, old);
                table_store(buf, (s * Q + 2 * width + i) * NT + tok, old + x);
            }
            __syncthreads();
            for (int z = tid; z < S * width * NT; z += 128) {
                int s = z / (width * NT), i = (z / NT) % width, tok = z % NT;
                int nn = blockIdx.y * NT + tok, k = (t0 + s) * GROUP + j;
#if ROW_MAJOR
                float x = stage[(s * GROUP + j) * NT + tok];
#else
                float x = nn < N && k < K ? X[(long long)k * N + nn] : 0.f;
#endif
                int offset = (s * Q + i) * NT + tok;
                table_store(buf, offset, table_load(buf, offset) - x);
            }
            __syncthreads();
            width *= 3;
        }
#else
        #pragma unroll
        for (int s = 0; s < S; ++s) {
            float x[GROUP];
            #pragma unroll
            for (int j = 0; j < GROUP; ++j) {
                int k = (t0 + s) * GROUP + j;
#if ROW_MAJOR
                x[j] = stage[(s * GROUP + j) * NT + token];
#else
                x[j] = n < N && k < K ? X[(long long)k * N + n] : 0.f;
#endif
            }
            for (int i = subgroup; i < Q; i += 128 / NT) {
                int code = i;
                float value = 0.f;
                #pragma unroll
                for (int j = 0; j < GROUP; ++j) {
                    value = signed_add(value, x[j], code % 3);
                    code /= 3;
                }
                table_store(buf, (s * Q + i) * NT + token, value);
            }
        }
        __syncthreads();
#endif
#if DIAGNOSTIC
        unsigned long long c1 = clock64();
#endif
        #pragma unroll
        for (int r = 0; r < ACCS; ++r) {
            int linear = tid + r * 128, m = m0 + linear / NT;
            if (linear < MT * NT && m < M) {
                #pragma unroll
                for (int s = 0; s < S; ++s) {
                    if (t0 + s < G) {
                        int code = P[(long long)(t0 + s) * M + m];
                        acc[r] += code < Q ? table_load(buf, (s * Q + code) * NT + token)
                                          : __int_as_float(0x7fffffff);
                    }
                }
            }
        }
#if DIAGNOSTIC
        unsigned long long c2 = clock64();
#endif
        __syncthreads(); // includes staging reuse, and all shared LUT readers
#if DIAGNOSTIC
        build_cycles += c1 - c0;
        lookup_cycles += c2 - c1;
        reuse_cycles += clock64() - c2;
#endif
    }
#if DIAGNOSTIC
    if (tid == 0) {
        int b = blockIdx.y * gridDim.x + blockIdx.x;
        cycles[b * 3] = build_cycles;
        cycles[b * 3 + 1] = lookup_cycles;
        cycles[b * 3 + 2] = reuse_cycles;
    }
#endif
    #pragma unroll
    for (int r = 0; r < ACCS; ++r) {
        int linear = tid + r * 128, m = m0 + linear / NT;
        if (linear < MT * NT && n < N && m < M) {
            float value = alpha ? acc[r] * alpha[m] : acc[r];
#if ROW_MAJOR
            Y[(long long)n * M + m] = value;
#else
            Y[(long long)m * N + n] = value;
#endif
        }
    }
}
