#include <cublasLt.h>
#include <cuda_runtime_api.h>
#include <array>
#include <new>

namespace {
struct Plan {
    cublasLtHandle_t handle{};
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t w{}, x{}, y{};
    std::array<cublasLtMatmulHeuristicResult_t,24> choices{};
    int count{};
    ~Plan() {
        if (y) cublasLtMatrixLayoutDestroy(y);
        if (x) cublasLtMatrixLayoutDestroy(x);
        if (w) cublasLtMatrixLayoutDestroy(w);
        if (op) cublasLtMatmulDescDestroy(op);
        if (handle) cublasLtDestroy(handle);
    }
};
}

extern "C" int lt_plan(int m,int n,int k,size_t capacity,const float* gain,Plan** out,int* count) {
    if (!out || !count || !gain || m<=0 || n<=0 || k<=0) return CUBLAS_STATUS_INVALID_VALUE;
    auto* plan=new(std::nothrow) Plan;
    if (!plan) return CUBLAS_STATUS_ALLOC_FAILED;
    #define CHECK(expr) do { auto status=(expr); if(status!=CUBLAS_STATUS_SUCCESS) { delete plan; return status; } } while(0)
    CHECK(cublasLtCreate(&plan->handle));
    CHECK(cublasLtMatmulDescCreate(&plan->op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    cublasOperation_t transpose=CUBLAS_OP_T;
    CHECK(cublasLtMatmulDescSetAttribute(plan->op,CUBLASLT_MATMUL_DESC_TRANSA,&transpose,sizeof(transpose)));
    CHECK(cublasLtMatmulDescSetAttribute(plan->op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&gain,sizeof(gain)));
    CHECK(cublasLtMatrixLayoutCreate(&plan->w,CUDA_R_8F_E4M3,k,n,k));
    CHECK(cublasLtMatrixLayoutCreate(&plan->x,CUDA_R_8F_E4M3,k,m,k));
    CHECK(cublasLtMatrixLayoutCreate(&plan->y,CUDA_R_16BF,n,m,n));
    cublasLtMatmulPreference_t preference{};
    CHECK(cublasLtMatmulPreferenceCreate(&preference));
    auto code=cublasLtMatmulPreferenceSetAttribute(preference,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                  &capacity,sizeof(capacity));
    if(code==CUBLAS_STATUS_SUCCESS)
        code=cublasLtMatmulAlgoGetHeuristic(plan->handle,plan->op,plan->w,plan->x,plan->y,plan->y,preference,
                                            int(plan->choices.size()),plan->choices.data(),&plan->count);
    cublasLtMatmulPreferenceDestroy(preference);
    CHECK(code);
    *count=plan->count;
    *out=plan;
    return 0;
}
extern "C" int lt_run(Plan* plan,int algo,const void* x,const void* w,void* out,void* scratch,
                      size_t bytes,cudaStream_t stream) {
    if(!plan || algo<0 || algo>=plan->count) return CUBLAS_STATUS_INVALID_VALUE;
    const float one=1.f,zero=0.f;
    return cublasLtMatmul(plan->handle,plan->op,&one,w,plan->w,x,plan->x,&zero,out,plan->y,
                          out,plan->y,&plan->choices[algo].algo,scratch,bytes,stream);
}
extern "C" void lt_destroy(Plan* plan) { delete plan; }
