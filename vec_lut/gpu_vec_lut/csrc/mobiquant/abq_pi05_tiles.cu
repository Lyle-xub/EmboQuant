// Tile sensitivity study on the same official ABQ main loop, including M=1.
#include "mma_any/aq_bmma_kernel.h"

template<int Bits, int Rows, int Cols, int WarpRows, int WarpCols, int MmaRows>
__device__ void tiled_group(const int* x, const int* w, const int* sums,
                            const float* delta, const float* offset, float* partial,
                            int m, int n, int* tile) {
    using Core = AqBMMAKernel<QuantType<8,Bits,false>,ShapeBase<Rows,Cols,128>,
          ShapeBase<WarpRows,WarpCols,128>,ShapeBase<MmaRows,8,128>,2,int,
          SwizzleIdentity,SwizzleIdentity,SwizzleIdentity>;
    const int g = blockIdx.z;
    Core core;
    core.mainLoop(m, n, 128, x + g * 8 * m * 4, w + g * Bits * n * 4, tile);
    constexpr int stride = Bits * Cols + Core::SKEW;
    for (int i=threadIdx.x; i<Rows*Cols; i+=Core::blockDims) {
        const int r = i / Cols, c = i % Cols;
        const int row = blockIdx.y * Rows + r, col = blockIdx.x * Cols + c;
        if (row >= m || col >= n) continue;
        int dot = 0;
        #pragma unroll
        for (int a=0; a<8; ++a) {
            int plane_dot = 0;
            #pragma unroll
            for (int b=0; b<Bits; ++b)
                plane_dot += tile[(a * Rows + r) * stride + b * Cols + c] * (1 << b);
            dot += plane_dot * (a == 7 ? -128 : 1 << a);
        }
        partial[(g * m + row) * n + col] =
            fmaf(float(dot), delta[g * n + col], sums[g * m + row] * offset[g * n + col]);
    }
}

#define ENTRY(B,R,C,WR,WC,MR) \
extern "C" __global__ void abq_tile_##R##x##C##_w##B(const int* x, const int* w, \
        const int* sums, const float* delta, const float* offset, float* partial, int m, int n) { \
    extern __shared__ int scratch[]; \
    tiled_group<B,R,C,WR,WC,MR>(x,w,sums,delta,offset,partial,m,n,scratch); \
}
#define TILES(B) \
    ENTRY(B,1,32,8,8*B,8) \
    ENTRY(B,2,64,16,8*B,16) \
    ENTRY(B,8,16,32,4*B,16) \
    ENTRY(B,16,8,32,4*B,16)
TILES(2)
TILES(4)
TILES(6)
TILES(8)
