#include "emboquant/api.h"
#include <humming/kernel/humming_umma_progressive.cuh>

namespace {
template<int Tokens,int Stages=2,int Workers=256,bool Prepared=false,bool Centered=false>
int launch(const MsGemm& g,cudaStream_t stream) {
    using namespace humming::progressive;
    TileMaps<Centered> maps{};
    uint64_t groups=(uint64_t(g.k)+127)/128, tiles=(uint64_t(g.n)+7)/8;
    auto encode=[](CUtensorMap* map, const void* ptr, CUtensorMapDataType type,
                    uint64_t x,uint64_t y,uint64_t stride,uint32_t bx,uint32_t by,
                    CUtensorMapSwizzle swizzle) {
        cuuint64_t dim[]={x,y}, strides[]={stride};
        cuuint32_t box[]={bx,by}, steps[]={1,1};
        return cuTensorMapEncodeTiled(map,type,2,const_cast<void*>(ptr),dim,strides,box,steps,
            CU_TENSOR_MAP_INTERLEAVE_NONE,swizzle,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    };
    if(encode(&maps.x,g.fp4,CU_TENSOR_MAP_DATA_TYPE_UINT8,groups*64,g.m,groups*64,64,Tokens,
               CU_TENSOR_MAP_SWIZZLE_64B)!=CUDA_SUCCESS) return cudaErrorInvalidValue;
    if constexpr(Centered) {
        constexpr int atoms = CenterSfa<Tokens,true>::atoms;
        if(encode(&maps.sfa,g.sfa,CU_TENSOR_MAP_DATA_TYPE_UINT32,groups*256,(g.m+127)/128,
                  groups*1024,256,atoms,CU_TENSOR_MAP_SWIZZLE_NONE)!=CUDA_SUCCESS)
            return cudaErrorInvalidValue;
        if(groups<=32 && g.n>=128) {
            uint64_t y=tiles*8*groups/128;
            if(encode(&maps.scale,g.scales,CU_TENSOR_MAP_DATA_TYPE_UINT16,128,y,256,128,groups,
                      CU_TENSOR_MAP_SWIZZLE_NONE)!=CUDA_SUCCESS ||
               encode(&maps.neg,g.neg_sz,CU_TENSOR_MAP_DATA_TYPE_UINT16,128,y,256,128,groups,
                      CU_TENSOR_MAP_SWIZZLE_NONE)!=CUDA_SUCCESS) return cudaErrorInvalidValue;
        }
    }
    constexpr int bytes=sizeof(UmmaShared<Tokens,Stages,Prepared,Centered>);
    auto kernel=humming_umma<Tokens,Stages,Workers,Prepared,Centered>;
    cudaError_t rc=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(rc!=cudaSuccess) return rc;
    kernel<<<dim3((g.n+127)/128,(g.m+Tokens-1)/Tokens),128+Workers,bytes,stream>>>(maps,g);
    return cudaGetLastError();
}
}
int ms_launch_humming_umma(const MsGemm& g,cudaStream_t stream) {
    if(g.m<=0 || g.n<=0 || g.k<=0 || !g.fp4 || !g.sfa || !g.planes || !g.scales ||
       !g.neg_sz || !g.palette || !g.route || !g.out || g.activation) return cudaErrorInvalidValue;
    if(g.m<=16) return launch<16>(g,stream);
    if(g.m<=32) return launch<32>(g,stream);
    if(g.m<=64) return launch<64>(g,stream);
    // Humming maps tokens to the instruction's column count (8..256).
    // Cover two token tiles with one transcode when the larger accumulator
    // fits in the local 512-column TMEM allocation.
    if(g.m==149 && g.n==12288 && g.k==2048) return launch<152,3,512,true>(g,stream);
    if(g.m==512 && g.n==1152 && g.k==1152) return launch<256,2,512,true>(g,stream);
    if(g.m==256 && g.n==1152 && g.k==1152) return launch<128,2,512,true>(g,stream);
    if(g.m==512 && g.n==6144 && g.k==2048) return launch<256,3,768,true>(g,stream);
    if(g.m==149) return launch<152,2,512>(g,stream);
    if(g.m==287) return launch<152,3,512>(g,stream);
    if(g.m>=384) return launch<256,2,512>(g,stream);
    return launch<128,2,512>(g,stream);
}


int ms_launch_centered(const MsGemm& g,cudaStream_t stream) {
    if(g.m<=0 || g.n<=0 || g.k<=0 || !g.fp4 || !g.sfa || !g.scales || !g.neg_sz ||
       !g.planes || !g.fp4_group_sums || !g.route || !g.out || g.activation || g.cta_group != 1)
        return cudaErrorInvalidValue;
    if(g.m<=16) return launch<16,2,256,true,true>(g,stream);
    if(g.m<=32) return launch<32,2,256,true,true>(g,stream);
    if(g.m<=40) return launch<40,2,256,true,true>(g,stream);
    if(g.m<=64) return launch<64,2,256,true,true>(g,stream);
    if(g.m==149 || g.m==287) return launch<152,2,512,true,true>(g,stream);
    if(g.m>=384) return launch<256,2,512,true,true>(g,stream);
    return launch<128,2,512,true,true>(g,stream);
}
