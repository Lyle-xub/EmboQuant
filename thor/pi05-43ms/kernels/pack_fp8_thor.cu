#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace {
template<int D>
__device__ __forceinline__ void encode(const unsigned* words, const __nv_bfloat16* scales,
                                      const __nv_bfloat16* centers, unsigned char* output,
                                      int k, int n, int kw, int col, float inv) {
    const int index = kw*n+col;
    const int plane = (k/16)*n;
    unsigned values[D];
    #pragma unroll
    for (int p=0; p<D; ++p) values[p] = words[p*plane+index];
    const int group = kw/8*n+col;
    const auto s = __bfloat162bfloat162(scales[group]);
    const auto c = __bfloat162bfloat162(centers[group]);
    constexpr float span = 1.0f / (1 << (2*(D-1)));
    unsigned result[4]{};
    #pragma unroll
    for (int i=0; i<8; ++i) {
        unsigned q0=0, q1=0;
        #pragma unroll
        for (int p=0; p<D; ++p) {
            q0 = 4*q0+(values[p]&3);
            q1 = 4*q1+((values[p]>>2)&3);
            values[p] >>= 4;
        }
        const auto q = __floats2bfloat162_rn(float(q0)*span-(2.0f-.5f*span),
                                             float(q1)*span-(2.0f-.5f*span));
        const auto val = __hfma2(q, s, c);
        float2 x = make_float2(__bfloat162float(val.x)*inv, __bfloat162float(val.y)*inv);
        const auto packed = __nv_cvt_float2_to_fp8x2(x, __NV_SATFINITE, __NV_E4M3);
        result[i/2] |= unsigned(packed) << (16*(i%2));
    }
    reinterpret_cast<uint4*>(output + size_t(col)*k + kw*16)[0] =
        make_uint4(result[0],result[1],result[2],result[3]);
}

template<int D>
__global__ void pack(const unsigned* w, const __nv_bfloat16* s, const __nv_bfloat16* c,
                     const float* descale, unsigned char* b, int k, int n) {
    const int col=blockIdx.x*blockDim.x+threadIdx.x;
    if (col>=n) return;
    const int kw=blockIdx.y*2;
    const float inv=1.0f / descale[0];
    encode<D>(w,s,c,b,k,n,kw,col,inv);
    if (kw+1<k/16) encode<D>(w,s,c,b,k,n,kw+1,col,inv);
}
}

extern "C" int thor_pack_e4m3(const unsigned* w, const __nv_bfloat16* s,
                              const __nv_bfloat16* c, const float* descale,
                              unsigned char* b, int k, int n, int bits, cudaStream_t stream) {
    if (k<=0 || n<=0 || k%16) return cudaErrorInvalidValue;
    constexpr unsigned threads=128;
    const dim3 grid((n+threads-1)/threads,(k/16+1)/2);
    switch (bits) {
        case 2: pack<1><<<grid,threads,0,stream>>>(w,s,c,descale,b,k,n); break;
        case 4: pack<2><<<grid,threads,0,stream>>>(w,s,c,descale,b,k,n); break;
        case 6: pack<3><<<grid,threads,0,stream>>>(w,s,c,descale,b,k,n); break;
        case 8: pack<4><<<grid,threads,0,stream>>>(w,s,c,descale,b,k,n); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaPeekAtLastError();
}
