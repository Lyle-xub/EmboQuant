// Compile the pinned SM110a CUTLASS variants with their graph-safe explicit workspace.
#include "gemm/fp4/alpamayo15_nvfp4_gemm_sm100.cu"

extern "C" int live_fp4_gemm_variant(const void* a, const void* sa, const void* b, const void* sb,
    void* out, int m, int n, int k, int tile, void* workspace, size_t bytes,
    const float* alpha, cudaStream_t stream) {
    return flash_rt::fp4::alpamayo15_nvfp4_gemm_bf16(a,sa,b,sb,out,m,n,k,tile,workspace,bytes,
        stream,n,alpha,0);
}

extern "C" size_t live_fp4_workspace(int m,int n,int k,int tile) {
    return flash_rt::fp4::alpamayo15_nvfp4_gemm_workspace(m,n,k,tile);
}
