// The original RTX weight-encoding functions are included verbatim for both the
// row-major adaptation and the exported historical-layout reference entry point.
#include "pi05_qg128_stream.cu"
#include "qg128_native.cu"
#include "kernels/nvfp4_prefill_sm120.cuh"

namespace {
__global__ void low_gains(float* values) {
    const int p = threadIdx.x;
    const float peak = values[p];
    values[p] = peak > 0.f ? peak * (1.f / 2688.f) : 1.f;
}

template<int Depth>
__device__ void low_payload(const uint32_t* words, const bf* scales, const bf* centers, float gain,
                            uint2* payload, uint8_t* sfb, int cols, int count) {
    for (int i = blockIdx.x*blockDim.x+threadIdx.x; i<count; i+=blockDim.x*gridDim.x) {
        float values[16], peak = 0.f;
        // N-major canonical order is contiguous along K after offline transpose.
        decode_group<Depth,true>(words,count,i,__bfloat162float(scales[i/8]),__bfloat162float(centers[i/8]),
                                 i%cols,cols*16,values,peak);
        const uint8_t sf = scale_ceil((peak/6.f)*(1.f/gain));
        const float combined = scale_value(sf)*gain;
        const float inv = combined>0.f ? 1.f/combined : 0.f;
        uint2 code{};
        #pragma unroll
        for (int j=0;j<8;++j) {
            code.x |= weight_nibble(values[j]*inv) << (4*j);
            code.y |= weight_nibble(values[j+8]*inv) << (4*j);
        }
        payload[i] = code;
        const int row=i/cols,group=i%cols;
        sfb[(row/128*(cols/4)+group/4)*512+(row%32)*16+(row/32%4)*4+group%4] = sf;
    }
}

__global__ void cogact_rtx_low_selected(const uint32_t* words, const bf* scales, const bf* centers,
    const int* bits, const int* previous, const float* gains, float* alpha, uint2* payload, uint8_t* sfb,
    int* actual, int* changed, int cols, int count) {
    const int depth = *bits/2;
    if (depth != 1 && depth != 2) { asm("trap;"); return; }
    const bool miss = !previous || *previous != *bits;
    const float gain = gains[depth-1];
    if (threadIdx.x==0 && blockIdx.x==0) {
        *actual = *bits;
        *changed = int(miss);
        *alpha = gain;
    }
    if (!miss) return;
    if (depth==1) low_payload<1>(words,scales,centers,gain,payload,sfb,cols,count);
    else low_payload<2>(words,scales,centers,gain,payload,sfb,cols,count);
}

__global__ void commit_rtx_low(const int* width, int* previous) { *previous = *width; }
}

extern "C" int live_rtx_gains(const unsigned* words,const bf* scale,const bf* center,float* gains,int count,
                              cudaStream_t stream) {
    if (!words || !scale || !center || !gains || count<=0) return cudaErrorInvalidValue;
    auto err=cudaMemsetAsync(gains,0,4*sizeof(float),stream);
    if (err!=cudaSuccess) return err;
    measure_peaks<<<blocks(count),threads,0,stream>>>(words,scale,center,reinterpret_cast<unsigned*>(gains),count);
    low_gains<<<1,4,0,stream>>>(gains);
    return cudaPeekAtLastError();
}

extern "C" int live_rtx_low(const uint32_t* words,const bf* scale,const bf* center,const int* bits,int* prev,
    const float* gains,float* alpha,uint2* code,uint8_t* sfb,int* actual,int* changed,int n,int k,
    cudaStream_t stream) {
    if (!words||!scale||!center||!bits||!gains||!alpha||!code||!sfb||!actual||!changed||n<=0||k<=0||
        n%128||k%128) return cudaErrorInvalidValue;
    const int count=n*(k/16);
    cogact_rtx_low_selected<<<blocks(count),threads,0,stream>>>(words,scale,center,bits,prev,gains,alpha,code,sfb,
        actual,changed,k/16,count);
    if (prev) commit_rtx_low<<<1,1,0,stream>>>(bits,prev);
    return cudaPeekAtLastError();
}

extern "C" int live_rtx_activation(const bf* x,int k,uint8_t* a,uint8_t* sfa,const float* unit,
    int m,cudaStream_t stream) {
    return flash_rt::nvfp4_prefill::quant(x,k,a,sfa,unit,m,k,stream);
}
