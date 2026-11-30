#include <cuda_runtime.h>
#include <cstdint>

// Canonical [plane,K16,N] -> SM120 mma.sync BF16 B-fragment order, mode 3.
// Each warp owns one (64 output channels,16 reduction elements) fragment.
__global__ void flashrt_pack_fragment_w2(const uint32_t* src,uint32_t* dst,int n,int kwords,int pn,int pkwords){
    int lane=threadIdx.x, tile=blockIdx.x, kw=blockIdx.y,p=blockIdx.z;
    for(int word=0;word<2;word++){
        uint32_t out=0;
        #pragma unroll
        for(int i=0;i<16;i++){
            int frag=word*16+(i%8)*2+i/8;
            int channel=64*tile+(frag/8)*16+((frag/4)%2)*8+lane/4;
            int token=((frag/2)%2)*8+(lane%4)*2+frag%2;
            uint32_t code=channel<n && kw<kwords ? src[(p*kwords+kw)*n+channel] : 0;
            out|=((code>>(2*token))&3u)<<(2*i);
        }
        dst[(p*pkwords+kw)*pn+tile*64+2*lane+word]=out;
    }
}
extern "C" int flashrt_fragment_pack(const uint32_t* src,uint32_t* dst,int n,int kwords,int pn,int pkwords,cudaStream_t stream){
    if(n<=0 || pn%64 || pn<n || kwords<=0 || pkwords<kwords || pkwords>65535)return int(cudaErrorInvalidValue);
    flashrt_pack_fragment_w2<<<dim3(pn/64,pkwords,4),32,0,stream>>>(src,dst,n,kwords,pn,pkwords);
    return int(cudaGetLastError());
}
