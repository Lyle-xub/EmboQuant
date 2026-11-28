// Groupwise PI05 adapter around ByteDance ABQ-LLM's unmodified AqBMMA main loop.
// The build script checks the upstream revision and imports its Apache-2.0 headers.
#include "mma_any/aq_bmma_kernel.h"

constexpr int group_size = 128;
constexpr int tile_rows = 4;
constexpr int tile_cols = 32;
constexpr unsigned full_warp = 0xffffffffu;

extern "C" __global__ void abq_pack_w(const unsigned char* codes, int* planes,
                                     int n, int k, int bits) {
    const int row = blockIdx.y;
    const int group = blockIdx.x;
    const int lane = threadIdx.x % 32, word = threadIdx.x / 32;
    int col = group * group_size + threadIdx.x;
    unsigned value = col < k ? codes[row * k + col] : 0;
    for (int b = 0; b < bits; ++b) {
        unsigned packed = __ballot_sync(full_warp, (value >> b) & 1);
        if (lane == 0) planes[((group * bits + b) * n + row) * 4 + word] = packed;
    }
}

template<bool pack>
__device__ void quantize_row(const half* x, int* planes, int* sums, float* scales,
                             half* xhat, int m, int k) {
    const int row = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    x += row * k;
    float peak = 0.0f;
    for (int i = threadIdx.x; i < k; i += blockDim.x)
        peak = fmaxf(peak, fabsf(__half2float(x[i])));
    __shared__ unsigned maxima[8];
    unsigned warp_max = __reduce_max_sync(full_warp, __float_as_uint(peak));
    if (!lane) maxima[warp] = warp_max;
    __syncthreads();
    unsigned block_max = __reduce_max_sync(full_warp, lane < 8 ? maxima[lane] : 0u);
    float scale = block_max ? __fdiv_rn(__uint_as_float(block_max), 127.f) : 1.f;
    if (pack && threadIdx.x == 0) scales[row] = scale;
    for (int group = warp; group < CEIL(k, group_size); group += 8) {
        int sum = 0;
        #pragma unroll
        for (int word = 0; word < 4; ++word) {
            int col = group * group_size + word * 32 + lane;
            float value = col < k ? __half2float(x[col]) : 0.f;
            int q = max(-127, min(127, __float2int_rn(__fdiv_rn(value, scale))));
            if constexpr (pack) {
                sum += q;
                #pragma unroll
                for (int bit = 0; bit < 8; ++bit) {
                    unsigned plane = __ballot_sync(full_warp, (q >> bit) & 1);
                    if (!lane) planes[((group * 8 + bit) * m + row) * 4 + word] = plane;
                }
            } else if (col < k) {
                xhat[row * k + col] = __float2half_rn(q * scale);
            }
        }
        if constexpr (pack) {
            int group_sum = __reduce_add_sync(full_warp, sum);
            if (!lane) sums[group * m + row] = group_sum;
        }
    }
}

extern "C" __global__ void abq_quant(const half* x, int* planes, int* sums, float* scales,
                                     int m, int k) {
    quantize_row<true>(x, planes, sums, scales, nullptr, m, k);
}
extern "C" __global__ void abq_fake_quant(const half* x, half* xhat, int m, int k) {
    quantize_row<false>(x, nullptr, nullptr, nullptr, xhat, m, k);
}

template<int bits>
__device__ void group_gemm(const int* x, const int* w, const int* sums,
                           const float* delta, const float* offset, float* partial,
                           int m, int n, int* scratch) {
    // Eight warps per CTA. A tile holds 8 activation planes times four rows.
    // The output features and the K-group are the x and z grid dimensions.
    using Core = AqBMMAKernel<QuantType<8,bits,false>, ShapeBase<tile_rows,tile_cols,128>,
        ShapeBase<16,bits * 8,128>, ShapeBase<16,8,128>, 2, int,
        SwizzleIdentity,SwizzleIdentity,SwizzleIdentity>;
    static_assert(Core::blockDims == 256);
    const int g = blockIdx.z;
    Core core;
    core.mainLoop(m, n, group_size, x + g * 8 * m * 4, w + g * bits * n * 4, scratch);
    // The official integer epilogue has one signedness flag for both inputs
    // and assumes full-K integer reduction. Decode signed A, unsigned W here
    // and apply the exported group affine before reducing over different groups.
    const int idx = threadIdx.x;
    if (idx >= tile_rows * tile_cols) return;
    const int r = idx / tile_cols, c = idx % tile_cols;
    const int row = blockIdx.y * tile_rows + r, col = blockIdx.x * tile_cols + c;
    if (row >= m || col >= n) return;
    constexpr int stride = bits * tile_cols + Core::SKEW;
    int dot = 0;
    #pragma unroll
    for (int a = 0; a < 8; ++a) {
        int weight_sum = 0;
        #pragma unroll
        for (int b = 0; b < bits; ++b)
            weight_sum += scratch[(a * tile_rows + r) * stride + b * tile_cols + c] * (1 << b);
        dot += weight_sum * (a == 7 ? -128 : 1 << a);
    }
    partial[(g * m + row) * n + col] =
        fmaf(float(dot), delta[g * n + col], sums[g * m + row] * offset[g * n + col]);
}

#define ABQ_GROUP_ENTRY(B) \
extern "C" __global__ void abq_group_w##B(const int* x, const int* w, const int* sums, \
        const float* delta, const float* offset, float* partial, int m, int n) { \
    extern __shared__ int scratch[]; \
    group_gemm<B>(x, w, sums, delta, offset, partial, m, n, scratch); \
}
ABQ_GROUP_ENTRY(2)
ABQ_GROUP_ENTRY(4)
ABQ_GROUP_ENTRY(6)
ABQ_GROUP_ENTRY(8)

extern "C" __global__ void abq_reduce(const float* partial, const float* scales,
                                      const float* bias, half* output, int m, int n, int groups) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m * n) return;
    float acc = 0.f;
    for (int g = 0; g < groups; ++g) acc += partial[g * m * n + i];
    output[i] = __float2half_rn(fmaf(acc, scales[i / n], bias ? bias[i % n] : 0.f));
}
