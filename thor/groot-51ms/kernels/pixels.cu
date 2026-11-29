#include <cuda_runtime.h>
#include <cstdint>

namespace {
// Qwen2-VL layout [view, tile_y, tile_x, merge_y, merge_x, C, temporal_copy, patch_y, patch_x].
__global__ void qwen_rgb256_patch(const uint8_t* images,const uint16_t* lut,uint16_t* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=2*256*256*3*2) return;
    int patch=i/1536, channel=(i%1536)/512, pixel=i%256;
    int view=patch/256, tile=patch%256;
    int x=((tile/4)%8)*32+(tile%2)*16+pixel%16;
    int y=(tile/32)*32+((tile%4)/2)*16+pixel/16;
    unsigned value=images[((view*256+y)*256+x)*3+channel];
    out[i]=lut[channel*256+value];
}
}

extern "C" int r1_qwen_patches(const uint8_t* source,const uint16_t* lut,uint16_t* out,cudaStream_t stream) {
    if (!source || !lut || !out) return cudaErrorInvalidValue;
    qwen_rgb256_patch<<<3072,256,0,stream>>>(source,lut,out);
    return cudaPeekAtLastError();
}
