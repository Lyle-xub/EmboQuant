#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int source_size=256, target=224,taps=6;
__device__ __forceinline__ uint8_t saturate(int acc) {
    return static_cast<uint8_t>(max(0,min(255,acc>>22)));
}

__global__ void cogact_bicubic_horizontal(const uint8_t* image,const int* first,const int* weights,uint8_t* stage) {
    const int p=blockIdx.x*blockDim.x+threadIdx.x;
    if (p>=source_size*target) return;
    const int x=p%target, y=p/target;
    const int start=first[x];
    int r=1<<21,g=r,b=r;
    #pragma unroll
    for (int j=0;j<taps;++j) {
        const int coeff=weights[x*taps+j];
        // Zero-weight padding at the right edge still needs an in-bounds load.
        const int i=3*(y*source_size+min(start+j,source_size-1));
        r+=coeff*image[i];g+=coeff*image[i+1];b+=coeff*image[i+2];
    }
    stage[3*p]=saturate(r);stage[3*p+1]=saturate(g);stage[3*p+2]=saturate(b);
}

template<bool Verify>
__global__ void cogact_bicubic_vertical_normalize(const uint8_t* stage,const int* first,const int* weights,
    const float* table,float* output,uint8_t* rgb) {
    const int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=target*target) return;
    const int x=p%target, y=p/target;
    const int start=first[y];
    int accum[3]={1<<21,1<<21,1<<21};
    #pragma unroll
    for(int j=0;j<taps;++j) {
        const int coeff=weights[y*taps+j];
        const int i=3*(min(start+j,source_size-1)*target+x);
        #pragma unroll
        for(int c=0;c<3;++c) accum[c]+=coeff*stage[i+c];
    }
    #pragma unroll
    for(int c=0;c<3;++c) {
        const uint8_t value=saturate(accum[c]);
        if constexpr(Verify) rgb[3*p+c]=value;
        output[c*target*target+p]=table[c*256+value];
        output[(c+3)*target*target+p]=table[(c+3)*256+value];
    }
}
}
extern "C" int cogact_pixels(const uint8_t* rgb256,const int* first,const int* weights,const float* table,
    uint8_t* stage,float* normalized,uint8_t* verify_rgb224,cudaStream_t stream) {
    if(!rgb256||!first||!weights||!table||!stage||!normalized) return cudaErrorInvalidValue;
    cogact_bicubic_horizontal<<<(source_size*target+255)/256,256,0,stream>>>(rgb256,first,weights,stage);
    const int blocks=(target*target+255)/256;
    if(verify_rgb224) cogact_bicubic_vertical_normalize<true><<<blocks,256,0,stream>>>(
        stage,first,weights,table,normalized,verify_rgb224);
    else cogact_bicubic_vertical_normalize<false><<<blocks,256,0,stream>>>(
        stage,first,weights,table,normalized,nullptr);
    return cudaPeekAtLastError();
}
