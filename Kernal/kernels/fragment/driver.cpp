#include <cuda.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>

namespace {
void check(CUresult result){ if(result!=CUDA_SUCCESS) throw result; }

struct Params {
    int k,n,bits,bias,bm,bn,bk,ctas,threads,smem,ctarows,ctacols;
    int tma_a,tma_b,tma_c,tma_scale,tma_zero,tma_bias,bulk,pdl;
};
struct Kernel {
    Params p;
    CUmodule module{};
    CUfunction fn{};
    CUcontext context{};
    int sms{};
    ~Kernel(){if(module)cuModuleUnload(module);}
};
void encode(CUtensorMap& m,void* ptr,CUtensorMapDataType dt,unsigned bytes,
            std::initializer_list<uint64_t> dims,std::initializer_list<uint32_t> box,
            CUtensorMapSwizzle sw=CU_TENSOR_MAP_SWIZZLE_NONE){
    std::array<uint64_t,4> strides{};std::array<uint32_t,5> step{1,1,1,1,1};
    uint64_t s=bytes;int i=0;for(auto d:dims){s*=d;if(i<int(dims.size())-1)strides[i]=s;i++;}
    check(cuTensorMapEncodeTiled(&m,dt,dims.size(),ptr,dims.begin(),strides.data(),box.begin(),step.data(),
          CU_TENSOR_MAP_INTERLEAVE_NONE,sw,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
}

extern "C" int flashrt_fragment_open(const char* path,const char* symbol,const int* params,void** handle){
    static_assert(sizeof(Params)==20*sizeof(int));
    try{
        auto k=std::make_unique<Kernel>();
        __builtin_memcpy(&k->p,params,sizeof(Params));
        auto& p=k->p;
        if(p.n%64 || p.k%128 || p.bits<2 || p.bits>8 || p.bits%2 || p.ctas<=0)
            return CUDA_ERROR_INVALID_VALUE;
        check(cuCtxGetCurrent(&k->context));CUdevice dev;check(cuCtxGetDevice(&dev));
        check(cuDeviceGetAttribute(&k->sms,CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,dev));
        check(cuModuleLoad(&k->module,path));check(cuModuleGetFunction(&k->fn,k->module,symbol));
        check(cuFuncSetAttribute(k->fn,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,p.smem));
        *handle=k.release();return 0;
    }catch(CUresult s){return s;}catch(...){return CUDA_ERROR_UNKNOWN;}
}

extern "C" int flashrt_fragment_launch(void* handle,void* a,void* b,void* scale,void* zero,
                                      void* bias,void* c,void* locks,int rows,CUstream stream){
    if(!handle || rows<=0 || !a || !b || !scale || !zero || !c || !locks)return CUDA_ERROR_INVALID_VALUE;
    try{
        auto& k=*static_cast<Kernel*>(handle);auto& p=k.p;
        CUcontext current;check(cuCtxGetCurrent(&current));if(current!=k.context)return CUDA_ERROR_INVALID_CONTEXT;
        if(bool(bias)!=bool(p.bias))return CUDA_ERROR_INVALID_VALUE;
        unsigned T=rows,N=p.n,K=p.k,BM=p.bm,BN=p.bn,BK=p.bk,D=p.bits/2;
        CUtensorMap A{},B{},C{},S{},Z{},Bias{};const auto bf=CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
        if(p.tma_a)encode(A,a,bf,2,{K,T},{BK==32?32u:64u,BM},BK==32?CU_TENSOR_MAP_SWIZZLE_64B:CU_TENSOR_MAP_SWIZZLE_128B);
        if(p.tma_b)encode(B,b,CU_TENSOR_MAP_DATA_TYPE_INT32,4,{16,N/16,K/16,D},{16,BN/16,BK/16,p.bulk?D:1});
        if(p.tma_c){
            const uint64_t dims[]={64,T,N/64};const uint64_t stride[]={2ull*N,128};
            const uint32_t box[]={64,unsigned(p.ctarows),unsigned(p.ctacols)/64};const uint32_t steps[]={1,1,1};
            check(cuTensorMapEncodeTiled(&C,bf,3,c,dims,stride,box,steps,CU_TENSOR_MAP_INTERLEAVE_NONE,
                CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        }
        const unsigned groups=(BK+127)/128;
        if(p.tma_scale)encode(S,scale,bf,2,{16,N/16,K/128,1},{16,BN/16,groups,1});
        if(p.tma_zero)encode(Z,zero,bf,2,{N,K/128,1},{BN,groups,1});
        if(p.tma_bias)encode(Bias,bias,bf,2,{32,N/32,1},{32,BN/32,1});
        void* nil=nullptr;unsigned top=1;bool long_ids=false;
        void* args[]={p.tma_a?(void*)&A:&a,p.tma_b?(void*)&B:&b,p.tma_c?(void*)&C:&c,&nil,&nil,
                      p.tma_scale?(void*)&S:&scale,p.tma_zero?(void*)&Z:&zero,p.tma_bias?(void*)&Bias:&bias,
                      &nil,&nil,&nil,&nil,&nil,&nil,&locks,&T,&top,&long_ids};
        CUlaunchConfig config{};config.gridDimX=k.sms*p.ctas;config.gridDimY=config.gridDimZ=1;
        config.blockDimX=p.threads;config.blockDimY=config.blockDimZ=1;config.sharedMemBytes=p.smem;
        config.hStream=stream;CUlaunchAttribute attr{};
        if(p.pdl){attr.id=CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
            attr.value.programmaticStreamSerializationAllowed=1;config.attrs=&attr;config.numAttrs=1;}
        return cuLaunchKernelEx(&config,k.fn,args,nullptr);
    }catch(CUresult e){return e;}catch(...){return CUDA_ERROR_UNKNOWN;}
}
