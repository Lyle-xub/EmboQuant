#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#ifdef THOR_GROOT_MSE_HW
#include <cuda_fp4.h>
#endif
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdint>

#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cute/tensor.hpp"

namespace groot_online {

constexpr int kThreads = 128;

template<int Depth>
__device__ __forceinline__ float affine(unsigned q, float scale, float center) {
    constexpr float step = 1.0f / (1 << (2*(Depth-1)));
    const float normalized = float(q)*step - (2.0f - 0.5f*step);
    const auto bf16 = __float2bfloat16_rn(fmaf(normalized,scale,center));
    return __half2float(__float2half_rn(__bfloat162float(bf16)));
}

template<int Depth>
__device__ __forceinline__ void decode(const unsigned* planes, int idx, int num_groups,
                                      float scale, float center, float (&values)[16]) {
    unsigned p[Depth];
    #pragma unroll
    for (int d=0; d<Depth; ++d) p[d] = planes[d*num_groups+idx];
    #pragma unroll
    for (int i=0; i<16; ++i) {
        unsigned code = 0;
        #pragma unroll
        for (int j=0; j<Depth; ++j) code = (code<<2) | ((p[j]>>(2*i))&3);
        values[i] = affine<Depth>(code,scale,center);
    }
}

template<int Depth>
__global__ void groot_online_affine(const unsigned* planes, const __nv_bfloat16* scales,
                                     const __nv_bfloat16* centers, half2* output, int groups) {
    const int idx = blockIdx.x*blockDim.x+threadIdx.x;
    if (idx >= groups) return;
    float values[16];
    decode<Depth>(planes,idx,groups,__bfloat162float(scales[idx/8]),__bfloat162float(centers[idx/8]),values);
    #pragma unroll
    for (int i=0; i<8; ++i)
        output[idx*8+i] = __floats2half2_rn(values[2*i],values[2*i+1]);
}

// Pinned FlashRT midpoint behavior: lower magnitude on ties, and sign from x < 0.
__device__ __forceinline__ unsigned encode_e2m1(float x) {
    const float a = fabsf(x);
    unsigned q;
    if (a<=0.25f) q=0;
    else if (a<=0.75f) q=1;
    else if (a<=1.25f) q=2;
    else if (a<=1.75f) q=3;
    else if (a<=2.5f) q=4;
    else if (a<=3.5f) q=5;
    else if (a<=5.0f) q=6;
    else q=7;
    return q | (x<0.0f ? 8u : 0u);
}

__device__ __forceinline__ float reconstruct(unsigned q) {
    // Two times the eight magnitudes fit in consecutive nibbles.
    const float v = float((0xc8643210u>>(4*(q&7u)))&15u) * 0.5f;
    return q&8u ? -v : v;
}

__device__ __forceinline__ float residual(float x, float scale, float inv) {
    return fmaf(reconstruct(encode_e2m1(x*inv)),scale,-x);
}

#ifdef THOR_GROOT_MSE_HW
__device__ __forceinline__ float midpoint_down(float value) {
    const float x = fabsf(value);
    const unsigned tie = (x==0.75f || x==1.75f || x==3.5f) ? 1u : 0u;
    return __uint_as_float(__float_as_uint(x)-tie);
}
__device__ __forceinline__ unsigned hardware_encode_pair(float lo,float hi) {
    // Native ties-to-even differs from FlashRT only where the lower nibble is
    // odd. Move those exact midpoints one F32 ULP toward the lower magnitude.
    const unsigned raw = __nv_cvt_float2_to_fp4x2(make_float2(midpoint_down(lo),midpoint_down(hi)),
                                                __NV_E2M1,cudaRoundNearest);
    const unsigned a = (isnan(lo) ? 7u : (raw&7u)) | (lo<0.f ? 8u : 0u);
    const unsigned b = (isnan(hi) ? 7u : ((raw>>4)&7u)) | (hi<0.f ? 8u : 0u);
    return a | (b<<4);
}
#endif

__device__ __constant__ float kMseMultipliers[9] = {.375f,.5f,.625f,.75f,.875f,1.f,1.125f,1.25f,1.5f};

__device__ __forceinline__ __nv_fp8_e4m3 mse_candidate(float amax,int index) {
    return __nv_fp8_e4m3(fmaxf(amax*(1.f/6.f)*kMseMultipliers[index],1.e-12f));
}

__device__ __forceinline__ uint2 quantize_values(const float (&values)[16], __nv_fp8_e4m3 scale) {
    const float inverse = 1.0f/static_cast<float>(scale);
    unsigned lo = 0,hi = 0;
#ifdef THOR_GROOT_MSE_HW
    #pragma unroll
    for (int i=0; i<4; ++i) {
        lo |= hardware_encode_pair(values[2*i]*inverse,values[2*i+1]*inverse)<<(8*i);
        hi |= hardware_encode_pair(values[8+2*i]*inverse,values[8+2*i+1]*inverse)<<(8*i);
    }
#else
    #pragma unroll
    for (int i=0; i<8; ++i) {
        lo |= encode_e2m1(values[i]*inverse)<<(4*i);
        hi |= encode_e2m1(values[8+i]*inverse)<<(4*i);
    }
#endif
    return make_uint2(lo,hi);
}

__device__ __forceinline__ uint2 mse_pack(const float (&values)[16], uint8_t& sf) {
    float amax = 0.0f;
    #pragma unroll
    for (int i=0; i<16; ++i) amax = fmaxf(amax,fabsf(values[i]));
    float best_error = FLT_MAX;
    __nv_fp8_e4m3 best_scale(1.e-12f);
    unsigned previous = 256;
    #pragma unroll 1
    for (int j=0; j<9; ++j) {
        const auto candidate = mse_candidate(amax,j);
        // Adjacent candidates can collapse to the same UE4M3 byte, especially
        // on small checkpoint weights. Repeating the exact score cannot win.
        if (candidate.__x==previous) continue;
        previous = candidate.__x;
        const float scale = static_cast<float>(candidate);
        const float inv = 1.0f/scale;
        float error = 0.0f;
#ifdef THOR_GROOT_MSE_HW
        #pragma unroll
        for (int i=0; i<8; ++i) {
            const unsigned pair = hardware_encode_pair(values[2*i]*inv,values[2*i+1]*inv);
            const float d0 = fmaf(reconstruct(pair&15u),scale,-values[2*i]);
            const float d1 = fmaf(reconstruct(pair>>4),scale,-values[2*i+1]);
            error = fmaf(d0,d0,error);
            error = fmaf(d1,d1,error);
        }
#else
        #pragma unroll
        for (int i=0; i<16; ++i) {
            const float delta = residual(values[i],scale,inv);
            error = fmaf(delta,delta,error);
        }
#endif
        if (error<best_error) {
            best_error = error;
            best_scale = candidate;
        }
    }
    sf = best_scale.__x;
    return quantize_values(values,best_scale);
}

__device__ __forceinline__ float choose4(unsigned code, float p0, float p1, float p2, float p3) {
    return code&2 ? (code&1 ? p3 : p2) : (code&1 ? p1 : p0);
}

__device__ __forceinline__ unsigned nibble_pack4(unsigned bits, unsigned palette) {
    const unsigned selector = (bits&3u) | ((bits&12u)<<2) | ((bits&48u)<<4) | ((bits&192u)<<6);
    const unsigned expanded = __byte_perm(palette,0,selector);
    return (expanded&15u) | ((expanded>>4)&0x00f0u) | ((expanded>>8)&0x0f00u) | ((expanded>>12)&0xf000u);
}

#ifdef THOR_GROOT_MSE_HIST
__device__ __forceinline__ float histogram_error(float d0, float d1, float d2, float d3,
                                                 int c0, int c1, int c2, int c3) {
    float error = fmaf(d0,d0*float(c0),0.0f);
    error = fmaf(d1,d1*float(c1),error);
    error = fmaf(d2,d2*float(c2),error);
    return fmaf(d3,d3*float(c3),error);
}

__device__ __forceinline__ bool separated_errors(float best, float second) {
    // Positive FP32 sums have at most 16 original or 5 histogram rounding
    // steps along a term's path. For finite half inputs, the smallest
    // nonzero residual is at least 2^-24, so squares cannot underflow.
    // A gap of 2^-17 of the second score bounds both accumulators' errors.
    return second-best > second*0x1p-17f;
}
#endif

template<bool Mse=true>
__device__ __forceinline__ uint2 pack_w2(unsigned word, float step, float center, uint8_t& sf) {
    const float p0 = affine<1>(0,step,center),p1 = affine<1>(1,step,center);
    const float p2 = affine<1>(2,step,center),p3 = affine<1>(3,step,center);
    constexpr unsigned mask = 0x55555555u;
    const unsigned lo = word&mask, hi = (word>>1)&mask;
    float amax = fmaxf((~(lo|hi)&mask) ? fabsf(p0) : 0.f,(lo&~hi) ? fabsf(p1) : 0.f);
    amax = fmaxf(amax,fmaxf((hi&~lo) ? fabsf(p2) : 0.f,(hi&lo) ? fabsf(p3) : 0.f));
    __nv_fp8_e4m3 best_scale(fmaxf(amax / 6.0f,1.e-12f));
    if constexpr (Mse) {
    float best_error = FLT_MAX;
    best_scale = __nv_fp8_e4m3(1.e-12f);
    unsigned previous = 256;
#ifdef THOR_GROOT_MSE_HIST
    const int c0 = __popc(~(lo|hi)&mask), c1 = __popc(lo&~hi);
    const int c2 = __popc(hi&~lo), c3 = __popc(hi&lo);
    float second_error = FLT_MAX;
    bool finite_errors = true;
    bool ordered = false;
    for (int pass=0; pass<2; ++pass) {
#endif
    #pragma unroll 1
    for (int j=0; j<9; ++j) {
        const auto candidate = mse_candidate(amax,j);
        if (candidate.__x==previous) continue;
        previous = candidate.__x;
        const float scale = static_cast<float>(candidate);
        const float inv = 1.0f/scale;
#ifdef THOR_GROOT_MSE_HW
        const unsigned pair0 = hardware_encode_pair(p0*inv,p1*inv);
        const unsigned pair1 = hardware_encode_pair(p2*inv,p3*inv);
        const float d0 = fmaf(reconstruct(pair0&15u),scale,-p0), d1 = fmaf(reconstruct(pair0>>4),scale,-p1);
        const float d2 = fmaf(reconstruct(pair1&15u),scale,-p2), d3 = fmaf(reconstruct(pair1>>4),scale,-p3);
#else
        const float d0=residual(p0,scale,inv),d1=residual(p1,scale,inv);
        const float d2=residual(p2,scale,inv),d3=residual(p3,scale,inv);
#endif
        float error = 0.0f;
#ifdef THOR_GROOT_MSE_HIST
        if (!ordered) {
            error = histogram_error(d0,d1,d2,d3,c0,c1,c2,c3);
            finite_errors &= isfinite(error);
            if (error < best_error) second_error = best_error;
            else if (error < second_error) second_error = error;
        } else {
#endif
        #pragma unroll
        for (int i=0; i<16; ++i) {
            // Keep the original FMA accumulation order. A histogram-weighted
            // sum is not necessarily byte-exact near a candidate tie.
            const float delta = choose4((word>>(2*i))&3,d0,d1,d2,d3);
            error = fmaf(delta,delta,error);
        }
#ifdef THOR_GROOT_MSE_HIST
        }
#endif
        if (error<best_error) {
            best_error=error;
            best_scale=candidate;
        }
    }
#ifdef THOR_GROOT_MSE_HIST
    if (ordered || (finite_errors && separated_errors(best_error,second_error))) break;
    best_scale = __nv_fp8_e4m3(1.e-12f);
    best_error = FLT_MAX;
    previous = 256;
    ordered = true;
    }
#endif
    }
    sf = best_scale.__x;
    const float inv = 1.0f/static_cast<float>(best_scale);
#ifdef THOR_GROOT_MSE_HW
    const unsigned pair0 = hardware_encode_pair(p0*inv,p1*inv);
    const unsigned pair1 = hardware_encode_pair(p2*inv,p3*inv);
    const unsigned palette = (pair0&15u) | ((pair0>>4)<<8) | ((pair1&15u)<<16) | ((pair1>>4)<<24);
#else
    const unsigned palette = encode_e2m1(p0*inv) | (encode_e2m1(p1*inv)<<8) |
                             (encode_e2m1(p2*inv)<<16) | (encode_e2m1(p3*inv)<<24);
#endif
    return make_uint2(nibble_pack4(word,palette) | (nibble_pack4(word>>8,palette)<<16),
                      nibble_pack4(word>>16,palette) | (nibble_pack4(word>>24,palette)<<16));
}

template<int Depth, class Layout>
__global__ void groot_online_mse(const unsigned* planes, const __nv_bfloat16* scales,
                                 const __nv_bfloat16* centers, uint2* output, uint8_t* sfb,
                                 Layout layout, int cols16, int groups) {
    const int idx = blockIdx.x*blockDim.x+threadIdx.x;
    if (idx>=groups) return;
    float values[16];
    decode<Depth>(planes,idx,groups,__bfloat162float(scales[idx/8]),__bfloat162float(centers[idx/8]),values);
    uint8_t scale;
    output[idx] = mse_pack(values,scale);
    sfb[layout(idx/cols16,(idx%cols16)*16,0)] = scale;
}

template<class Layout>
__global__ void groot_online_mse_w2(const unsigned* planes, const __nv_bfloat16* scales,
                                    const __nv_bfloat16* centers, uint2* output, uint8_t* sfb,
                                    Layout layout, int cols16, int groups) {
    const int idx = blockIdx.x*blockDim.x+threadIdx.x;
    if (idx>=groups) return;
    uint8_t scale;
    output[idx] = pack_w2(planes[idx],__bfloat162float(scales[idx/8]),
                          __bfloat162float(centers[idx/8]),scale);
    sfb[layout(idx/cols16,(idx%cols16)*16,0)] = scale;
}

template<int Depth, class Layout>
__global__ void groot_online_maxabs(const unsigned* planes, const __nv_bfloat16* scales,
                                    const __nv_bfloat16* centers, uint2* output, uint8_t* sfb,
                                    Layout layout, int cols16, int groups) {
    const int idx = blockIdx.x*blockDim.x+threadIdx.x;
    if (idx>=groups) return;
    float values[16];
    decode<Depth>(planes,idx,groups,__bfloat162float(scales[idx/8]),__bfloat162float(centers[idx/8]),values);
    float amax = 0.0f;
    #pragma unroll
    for (int i=0; i<16; ++i) amax = fmaxf(amax,fabsf(values[i]));
    const __nv_fp8_e4m3 scale(fmaxf(amax / 6.0f,1.e-12f));
    output[idx] = quantize_values(values,scale);
    sfb[layout(idx/cols16,(idx%cols16)*16,0)] = scale.__x;
}

template<class Layout>
__global__ void groot_online_maxabs_w2(const unsigned* planes, const __nv_bfloat16* scales,
                                       const __nv_bfloat16* centers, uint2* output, uint8_t* sfb,
                                       Layout layout, int cols16, int groups) {
    const int idx = blockIdx.x*blockDim.x+threadIdx.x;
    if (idx>=groups) return;
    uint8_t scale;
    output[idx] = pack_w2<false>(planes[idx],__bfloat162float(scales[idx/8]),
                                 __bfloat162float(centers[idx/8]),scale);
    sfb[layout(idx/cols16,(idx%cols16)*16,0)] = scale;
}
}

extern "C" int thor_groot_qg128_affine(const unsigned* planes,const __nv_bfloat16* scales,
    const __nv_bfloat16* centers,half2* output,int n,int k,int bits,cudaStream_t stream) {
    using namespace groot_online;
    if (!planes || !scales || !centers || !output || n<=0 || k<=0 || k%128) return cudaErrorInvalidValue;
    const int count = n*(k/16);
    const int grid = (count+kThreads-1)/kThreads;
    #define DECODE(P) groot_online_affine<P><<<grid,kThreads,0,stream>>>(planes,scales,centers,output,count)
    switch(bits) {
        case 2: DECODE(1); break;
        case 4: DECODE(2); break;
        case 6: DECODE(3); break;
        case 8: DECODE(4); break;
        default: return cudaErrorInvalidValue;
    }
    #undef DECODE
    return cudaPeekAtLastError();
}

extern "C" int thor_groot_qg128_mse(const unsigned* planes,const __nv_bfloat16* scales,
    const __nv_bfloat16* centers,uint2* output,uint8_t* sfb,int n,int k,int bits,cudaStream_t stream) {
    using namespace groot_online;
    if (!planes || !scales || !centers || !output || !sfb || n<=0 || k<=0 || n%128 || k%128)
        return cudaErrorInvalidValue;
    const int cols = k/16;
    const int count = n*cols;
    const int grid = (count+kThreads-1)/kThreads;
    using Config = cutlass::detail::Sm1xxBlockScaledConfig<16>;
    const auto layout = Config::tile_atom_to_shape_SFB(cute::make_shape(1,n,k,1));
    #define PARAMS planes,scales,centers,output,sfb,layout,cols,count
    #define MSE(P) groot_online_mse<P><<<grid,kThreads,0,stream>>>(PARAMS)
    switch(bits) {
        case 2: groot_online_mse_w2<<<grid,kThreads,0,stream>>>(PARAMS); break;
        case 4: MSE(2); break;
        case 6: MSE(3); break;
        case 8: MSE(4); break;
        default: return cudaErrorInvalidValue;
    }
    #undef MSE
    #undef PARAMS
    return cudaPeekAtLastError();
}

extern "C" int thor_groot_qg128_maxabs(const unsigned* planes,const __nv_bfloat16* scales,
    const __nv_bfloat16* centers,uint2* output,uint8_t* sfb,int n,int k,int bits,cudaStream_t stream) {
    using namespace groot_online;
    if (!planes || !scales || !centers || !output || !sfb || n<=0 || k<=0 || n%128 || k%128)
        return cudaErrorInvalidValue;
    const int cols = k/16;
    const int count = n*cols;
    const int grid = (count+kThreads-1)/kThreads;
    using Config = cutlass::detail::Sm1xxBlockScaledConfig<16>;
    const auto layout = Config::tile_atom_to_shape_SFB(cute::make_shape(1,n,k,1));
    #define PARAMS planes,scales,centers,output,sfb,layout,cols,count
    #define MAXABS(P) groot_online_maxabs<P><<<grid,kThreads,0,stream>>>(PARAMS)
    switch(bits) {
        case 2: groot_online_maxabs_w2<<<grid,kThreads,0,stream>>>(PARAMS); break;
        case 4: MAXABS(2); break;
        case 6: MAXABS(3); break;
        case 8: MAXABS(4); break;
        default: return cudaErrorInvalidValue;
    }
    #undef MAXABS
    #undef PARAMS
    return cudaPeekAtLastError();
}
