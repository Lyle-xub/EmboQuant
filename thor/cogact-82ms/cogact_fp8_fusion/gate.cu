#include "qg128_port_consumers.cu"
#include "compact.cuh"
#include <cub/block/block_reduce.cuh>

namespace {
constexpr int rows=287,hidden=11008,parts=256;

__global__ void rtx_bf16_silu_table(__nv_bfloat16* lookup) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    const float x=__bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(i)));
    lookup[i]=__float2bfloat16_rn(x/(1.f+expf(-x)));
}

__global__ void cogact_strict_swiglu_compact_peak(const uint4* joined,const __nv_bfloat16* lookup,
                                                  uint4* compact,float* partial) {
    using Reduce=cub::BlockReduce<float,256>;
    __shared__ typename Reduce::TempStorage scratch;
    float peak=0.f;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<rows*hidden/8;i+=parts*256) {
        const int from=i+(i/(hidden/8))*(hidden/8);
        const uint4 gate=joined[from],up=joined[from+hidden/8];
        const auto* g=reinterpret_cast<const unsigned short*>(&gate);
        const auto* u=reinterpret_cast<const __nv_bfloat16*>(&up);
        uint4 result;
        auto* y=reinterpret_cast<__nv_bfloat16*>(&result);
        #pragma unroll
        for(int j=0;j<8;++j) {
            y[j]=__float2bfloat16_rn(__bfloat162float(lookup[g[j]])*__bfloat162float(u[j]));
            peak=fmaxf(peak,fabsf(__bfloat162float(y[j])));
        }
        compact[i]=result;
    }
    const float maxval=Reduce(scratch).Reduce(peak,live_e4m3::Maximum());
    if(!threadIdx.x) partial[blockIdx.x]=maxval;
}
}
extern "C" int strict_e4m3_lut(__nv_bfloat16* lookup,cudaStream_t stream) {
    if(!lookup) return cudaErrorInvalidValue;
    rtx_bf16_silu_table<<<256,256,0,stream>>>(lookup);
    return cudaPeekAtLastError();
}
extern "C" int strict_e4m3_gate(const uint4* joined,const __nv_bfloat16* lookup,uint4* compact,
    float* partial,uint2* packed,float* gain,cudaStream_t stream) {
    if(!joined||!lookup||!compact||!partial||!packed||!gain) return cudaErrorInvalidValue;
    cogact_strict_swiglu_compact_peak<<<parts,256,0,stream>>>(joined,lookup,compact,partial);
    live_e4m3::compact_to_fp8<parts,true><<<384,256,0,stream>>>(compact,partial,packed,gain,rows*hidden/8);
    return cudaPeekAtLastError();
}
