#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

// Canonical packed input is [plane, K/16, N]. The native GEMM consumes
// FP8 [N, K]. Keep the producer's 16-byte vectors coalesced in shared
// memory, then transpose the vectors with a warp-friendly XOR layout.
namespace gate_tiler {
template<int Depth>
__device__ __forceinline__ uint4 reconstruct(const unsigned* source, const __nv_bfloat16* scale,
                                             const __nv_bfloat16* center, int kw, int col,
                                             int n, int plane_size, float inv) {
    const int address = kw*n+col;
    unsigned code[Depth];
    #pragma unroll
    for (int d=0; d<Depth; ++d) code[d]=source[d*plane_size+address];
    const int group = (kw/8)*n+col;
    const auto s = __bfloat162bfloat162(scale[group]);
    const auto c = __bfloat162bfloat162(center[group]);
    constexpr float span=1.f/float(1<<(2*(Depth-1)));
    unsigned out[4];
    #pragma unroll
    for (int i=0; i<4; ++i) {
        unsigned word=0;
        #pragma unroll
        for (int j=0; j<2; ++j) {
            unsigned lo=0, hi=0;
            #pragma unroll
            for (int d=0;d<Depth;++d) {
                lo=4*lo+(code[d]&3);
                hi=4*hi+((code[d]>>2)&3);
                code[d]>>=4;
            }
            const auto q=__floats2bfloat162_rn(float(lo)*span-(2.f-.5f*span),
                                               float(hi)*span-(2.f-.5f*span));
            const auto x=__hfma2(q,s,c);
            const auto two=make_float2(__bfloat162float(x.x)*inv,__bfloat162float(x.y)*inv);
            word|=unsigned(__nv_cvt_float2_to_fp8x2(two,__NV_SATFINITE,__NV_E4M3))<<(16*j);
        }
        out[i]=word;
    }
    return make_uint4(out[0],out[1],out[2],out[3]);
}

template<int Depth,int Columns,int Words,int Threads>
__global__ void gate_pack_tiled(const unsigned* data, const __nv_bfloat16* s,
                                 const __nv_bfloat16* c, const float* descale, uint4* output,
                                 int k, int n) {
    __shared__ __align__(16) uint4 tile[Columns*Words];
    const int first_col = blockIdx.x*Columns;
    const int first_word = blockIdx.y*Words;
    const int kw = k/16;
    const int total = kw*n;
    const float inv = 1.f / descale[0];
    #pragma unroll
    for (int i=threadIdx.x; i<Columns*Words; i+=Threads) {
        const int r=i/Columns, col=i%Columns;
        tile[r*Columns+(col^(r&7))] = reconstruct<Depth>(
            data,s,c,first_word+r,first_col+col,n,total,inv);
    }
    __syncthreads();
    #pragma unroll
    for (int i=threadIdx.x; i<Columns*Words; i+=Threads) {
        const int col=i/Words, r=i%Words;
        output[size_t(first_col+col)*kw+first_word+r] = tile[r*Columns+(col^(r&7))];
    }
}

template<int Depth,int Col,int Words,int Threads>
int launch(const unsigned* w,const __nv_bfloat16* s,const __nv_bfloat16* c,const float* descale,
           uint4* b,int k,int n,cudaStream_t stream) {
    if (k%(Words*16) || n%Col) return cudaErrorInvalidValue;
    gate_pack_tiled<Depth,Col,Words,Threads><<<dim3(n/Col,k/(Words*16)),Threads,0,stream>>>(w,s,c,descale,b,k,n);
    return cudaPeekAtLastError();
}

template<int Depth>
int select(const unsigned* w,const __nv_bfloat16* s,const __nv_bfloat16* c,const float* d,
           uint4* b,int k,int n,int cfg,cudaStream_t stream) {
    switch (cfg) {
        case 0: return launch<Depth,32,8,128>(w,s,c,d,b,k,n,stream);
        case 1: return launch<Depth,64,8,128>(w,s,c,d,b,k,n,stream);
        case 2: return launch<Depth,64,8,256>(w,s,c,d,b,k,n,stream);
        case 3: return launch<Depth,64,16,256>(w,s,c,d,b,k,n,stream);
        case 4: return launch<Depth,32,16,128>(w,s,c,d,b,k,n,stream);
        default: return cudaErrorInvalidValue;
    }
}
} // namespace gate_tiler

extern "C" int thor_gate_pack_tiled(const unsigned* w,const __nv_bfloat16* s,
                                     const __nv_bfloat16* c,const float* d,uint4* b,
                                     int k,int n,int bits,int cfg,cudaStream_t stream) {
    if (!w || !s || !c || !d || !b || k<=0 || n<=0) return cudaErrorInvalidValue;
    switch (bits) {
        case 2: return gate_tiler::select<1>(w,s,c,d,b,k,n,cfg,stream);
        case 4: return gate_tiler::select<2>(w,s,c,d,b,k,n,cfg,stream);
        case 6: return gate_tiler::select<3>(w,s,c,d,b,k,n,cfg,stream);
        case 8: return gate_tiler::select<4>(w,s,c,d,b,k,n,cfg,stream);
        default: return cudaErrorInvalidValue;
    }
}
