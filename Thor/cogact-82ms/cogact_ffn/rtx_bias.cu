#include "gemm/fp4/cutlass_fp4_gemm_bias_bf16_sm100.cu"

extern "C" int live_rtx_bias_gemm(const void* a,const void* sfa,const void* b,const void* sfb,
    const void* bias,void* d,int m,int n,int k,const float* gain,void* ws,size_t bytes,cudaStream_t stream) {
    using namespace flash_rt::fp4::bias_bf16_gemm;
    auto args = make_args<GemmBias,ElementCD,ElementCD>(a,sfa,b,sfb,d,d,m,n,k);
    args.epilogue.thread.alpha_ptr = gain;
    args.epilogue.thread.beta = 0.f;
    args.epilogue.thread.bias_ptr = static_cast<const ElementCD*>(bias);
    GemmBias gemm;
    auto status = gemm.can_implement(args);
    if (status != cutlass::Status::kSuccess) return 0x10000 | int(status);
    const auto required = GemmBias::get_workspace_size(args);
    if (required > bytes) return 0x40000;
    status = gemm.initialize(args, required ? ws : nullptr,stream);
    if (status != cutlass::Status::kSuccess) return 0x20000 | int(status);
    status = gemm.run(stream);
    return status == cutlass::Status::kSuccess ? 0 : 0x30000 | int(status);
}
