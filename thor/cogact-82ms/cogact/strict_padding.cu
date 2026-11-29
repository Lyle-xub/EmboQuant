#include <cuda_runtime.h>
#include <stdint.h>

// Clear every padded E4M3 element or NVFP4 nibble, and fully padded SFB
// groups. The native conversion has already chosen its gain from real values.
__global__ void clear_packet(uint8_t* data,uint8_t* sfb,const int* refresh,int n,int k,
                             int pn,int pk,int fp4,int row0) {
    if (!*refresh) return;
    const int row=row0+blockIdx.x;
    if (row>=pn) return;
    const int first=row<n?k:0;
    if (!fp4) {
        for(int j=first+threadIdx.x;j<pk;j+=blockDim.x) data[row*pk+j]=0;
        return;
    }
    const int bytes=pk/2;
    if ((first&1) && threadIdx.x==0) data[row*bytes+first/2]&=15;
    for(int b=(first+1)/2+threadIdx.x;b<bytes;b+=blockDim.x) data[row*bytes+b]=0;
    for(int g=(first+15)/16+threadIdx.x;g<pk/16;g+=blockDim.x) {
        const int off=(row/128*(pk/64)+g/4)*512+(row%32)*16+(row/32%4)*4+g%4;
        sfb[off]=0;
    }
}

extern "C" int qg128_zero_extension(void* payload,void* sfb,const int* refresh,
                                     int n,int k,int pn,int pk,int fp4,cudaStream_t stream) {
    if (!payload || !refresh || (fp4 && !sfb) || n<=0 || k<=0 || n>pn || k>pk ||
        pn%128 || pk%128) return cudaErrorInvalidValue;
    const int row0=k==pk?n:0;
    if (pn>row0) clear_packet<<<pn-row0,64,0,stream>>>(static_cast<uint8_t*>(payload),
        static_cast<uint8_t*>(sfb),refresh,n,k,pn,pk,fp4,row0);
    return cudaPeekAtLastError();
}
