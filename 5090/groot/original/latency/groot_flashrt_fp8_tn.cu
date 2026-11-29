// Compatibility for the pinned fused FP8 GR00T frontend on CUDA 12.8.
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <map>
#include <tuple>

namespace {
struct Shape {
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t w{},a{},out{};
    cublasLtMatmulAlgo_t algo{};
};

struct Runner {
    cublasLtHandle_t handle{};
    void* scratch{};
    std::map<std::tuple<int,int,int>,Shape> shapes;
};
constexpr size_t capacity=32u<<20;

__global__ void fp8_weight_kn_to_nk(const unsigned char* kn,unsigned char* nk,int n,int k) {
    __shared__ unsigned char tile[32][33];
    const int x=blockIdx.x*32+threadIdx.x,y=blockIdx.y*32+threadIdx.y;
    #pragma unroll
    for(int j=0;j<32;j+=8) if(x<n && y+j<k) tile[threadIdx.y+j][threadIdx.x]=kn[(y+j)*n+x];
    __syncthreads();
    const int xo=blockIdx.y*32+threadIdx.x,yo=blockIdx.x*32+threadIdx.y;
    #pragma unroll
    for(int j=0;j<32;j+=8) if(xo<k && yo+j<n) nk[(yo+j)*k+xo]=tile[threadIdx.x][threadIdx.y+j];
}

int create_shape(Runner* state,Shape& dst,int m,int n,int k) {
    const cublasOperation_t t=CUBLAS_OP_T,normal=CUBLAS_OP_N;
    #define BLAS(call) if(const auto status=(call);status!=CUBLAS_STATUS_SUCCESS)return int(status)
    BLAS(cublasLtMatmulDescCreate(&dst.op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    BLAS(cublasLtMatmulDescSetAttribute(dst.op,CUBLASLT_MATMUL_DESC_TRANSA,&t,sizeof(t)));
    BLAS(cublasLtMatmulDescSetAttribute(dst.op,CUBLASLT_MATMUL_DESC_TRANSB,&normal,sizeof(normal)));
    BLAS(cublasLtMatrixLayoutCreate(&dst.w,CUDA_R_8F_E4M3,k,n,k));
    BLAS(cublasLtMatrixLayoutCreate(&dst.a,CUDA_R_8F_E4M3,k,m,k));
    BLAS(cublasLtMatrixLayoutCreate(&dst.out,CUDA_R_16F,n,m,n));
    return 0;
    #undef BLAS
}
}

extern "C" int flashrt_tn_create(void** out) {
    auto* state=new Runner;
    if(auto s=cublasLtCreate(&state->handle);s!=CUBLAS_STATUS_SUCCESS) {delete state;return int(s);}
    if(auto s=cudaMalloc(&state->scratch,capacity);s!=cudaSuccess) {
        cublasLtDestroy(state->handle);delete state;return 1000+int(s);
    }
    *out=state;
    return 0;
}

extern "C" int flashrt_tn_transpose(const void* kn,void* nk,int n,int k,cudaStream_t stream) {
    fp8_weight_kn_to_nk<<<dim3((n+31)/32,(k+31)/32),dim3(32,8),0,stream>>>(
        static_cast<const unsigned char*>(kn),static_cast<unsigned char*>(nk),n,k);
    const auto status=cudaGetLastError();
    return status==cudaSuccess ? 0 : 1000+int(status);
}

extern "C" int flashrt_tn_fp16(void* runner,const void* a,const void* weights,void* out,int m,int n,int k,
                                 const float* a_scale,const float* w_scale,cudaStream_t stream) {
    auto* state=static_cast<Runner*>(runner);
    const auto key=std::make_tuple(m,n,k);
    auto iter=state->shapes.find(key);
    const bool first=iter==state->shapes.end();
    Shape local;
    if(first) {
        if(int status=create_shape(state,local,m,n,k)) return status;
    }
    auto& shape=first ? local : iter->second;
    #define BLAS(call) if(const auto status=(call);status!=CUBLAS_STATUS_SUCCESS)return int(status)
    BLAS(cublasLtMatmulDescSetAttribute(shape.op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&w_scale,sizeof(w_scale)));
    BLAS(cublasLtMatmulDescSetAttribute(shape.op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&a_scale,sizeof(a_scale)));
    if(first) {
        cublasLtMatmulPreference_t pref;
        BLAS(cublasLtMatmulPreferenceCreate(&pref));
        BLAS(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&capacity,sizeof(capacity)));
        cublasLtMatmulHeuristicResult_t h{};
        int found=0;
        const auto status=cublasLtMatmulAlgoGetHeuristic(state->handle,shape.op,shape.w,shape.a,shape.out,shape.out,pref,1,&h,&found);
        cublasLtMatmulPreferenceDestroy(pref);
        if(status!=CUBLAS_STATUS_SUCCESS||!found) return status==CUBLAS_STATUS_SUCCESS ? 15 : int(status);
        shape.algo=h.algo;
        state->shapes.emplace(key,shape);
    }
    float alpha=1.f,beta=0.f;
    return int(cublasLtMatmul(state->handle,shape.op,&alpha,weights,shape.w,a,shape.a,&beta,out,shape.out,out,
                              shape.out,&shape.algo,state->scratch,capacity,stream));
    #undef BLAS
}
