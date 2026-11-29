#include <cuda_runtime.h>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>

namespace {
using namespace cute;
using E8 = cutlass::float_e4m3_t;
using E16 = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Arch = cutlass::arch::Sm100;
using OpClass = cutlass::arch::OpClassTensorOp;
using Tile = Shape<_256,_128,_128>;
using Cluster = Shape<_2,_1,_1>;
using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<Arch,OpClass,Tile,Cluster,
    cutlass::epilogue::collective::EpilogueTileAuto,float,float,void,Row,8,E16,Row,8,
    cutlass::epilogue::TmaWarpSpecialized2Sm>::CollectiveOp;
using Main = typename cutlass::gemm::collective::CollectiveBuilder<Arch,OpClass,E8,Row,16,E8,Col,16,
    float,Tile,Cluster,cutlass::gemm::collective::StageCountAutoCarveout<sizeof(Epi::SharedStorage)>,
    cutlass::gemm::KernelTmaWarpSpecialized2SmSm100>::CollectiveOp;
using Base = cutlass::gemm::kernel::GemmUniversal<Shape<int,int,int,int>,Main,Epi,void>;
// A distinct actual CUDA kernel name keeps the fixed attention projections
// separately auditable from the 32 conditionally routed FFNs.
struct CogActQkvoSm110aE4m3Bf16 : Base {};
using Kernel = CogActQkvoSm110aE4m3Bf16;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
}  // namespace

extern "C" int cogact_qkvo_gemm(const void* a, const void* b, void* d, int m, int n, int k,
                               const float* alpha, void* workspace, size_t bytes, cudaStream_t stream) {
    if (!a || !b || !d || !alpha || m <= 0 || n <= 0 || k <= 0)
        return int(cudaErrorInvalidValue);
    const auto sa = cutlass::make_cute_packed_stride(Kernel::StrideA{}, {m,k,1});
    const auto sb = cutlass::make_cute_packed_stride(Kernel::StrideB{}, {n,k,1});
    const auto sd = cutlass::make_cute_packed_stride(Kernel::StrideD{}, {m,n,1});
    Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {m,n,k,1},
        {static_cast<const E8*>(a),sa,static_cast<const E8*>(b),sb},
        {{1.0f,0.0f},nullptr,sd,static_cast<E16*>(d),sd}};
    args.epilogue.thread.alpha_ptr = alpha;
    Gemm gemm;
    auto status = gemm.can_implement(args);
    if (status != cutlass::Status::kSuccess) return 0x10000 + int(status);
    const size_t required = Gemm::get_workspace_size(args);
    if (required > bytes) return 0x40000;
    status = gemm.initialize(args,required ? workspace : nullptr,stream);
    if (status != cutlass::Status::kSuccess) return 0x20000 + int(status);
    status = gemm.run(stream);
    return status == cutlass::Status::kSuccess ? 0 : 0x30000 + int(status);
}
