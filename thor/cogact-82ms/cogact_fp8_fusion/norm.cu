#include "compact.cuh"
#include <cub/block/block_reduce.cuh>

namespace {
constexpr int rows=287,k=4096,threads=128;
// The original model's CUB 128-lane reduction and sequential per-lane FMAs.
__global__ void cogact_strict_norm_compact_peak(const __nv_bfloat16* x,const __nv_bfloat16* gamma,
                                                __nv_bfloat16* compact,float* row_peaks,float eps) {
    using Reduce=cub::BlockReduce<float,threads>;
    __shared__ typename Reduce::TempStorage scratch;
    __shared__ float reciprocal;
    float saved[k/threads];
    const int lane=threadIdx.x,row=blockIdx.x;
    float ss=0.f;
    #pragma unroll
    for(int j=0;j<k/threads;++j) {
        const float value=__bfloat162float(x[row*k+j*threads+lane]);
        ss=fmaf(value,value,ss); saved[j]=value;
    }
    const float total=Reduce(scratch).Sum(ss);
    if(!lane) reciprocal=rsqrtf(total/k+eps);
    __syncthreads();
    float peak=0.f;
    #pragma unroll
    for(int j=0;j<k/threads;++j) {
        const int col=j*threads+lane;
        const float normalized=__bfloat162float(__float2bfloat16_rn(saved[j]*reciprocal));
        const auto product=__float2bfloat16_rn(normalized*__bfloat162float(gamma[col]));
        compact[row*k+col]=product;
        peak=fmaxf(peak,fabsf(__bfloat162float(product)));
    }
    const float result=Reduce(scratch).Reduce(peak,live_e4m3::Maximum());
    if(!lane) row_peaks[row]=result;
}
}
extern "C" int strict_e4m3_norm(const __nv_bfloat16* x,const __nv_bfloat16* gamma,__nv_bfloat16* compact,
    float* peaks,uint2* packed,float* gain,float eps,cudaStream_t stream) {
    if(!x||!gamma||!compact||!peaks||!packed||!gain||!(eps>0.f)) return cudaErrorInvalidValue;
    cogact_strict_norm_compact_peak<<<rows,threads,0,stream>>>(x,gamma,compact,peaks,eps);
    live_e4m3::compact_to_fp8<rows,false><<<384,256,0,stream>>>(reinterpret_cast<const uint4*>(compact),
        peaks,packed,gain,rows*k/8);
    return cudaPeekAtLastError();
}
