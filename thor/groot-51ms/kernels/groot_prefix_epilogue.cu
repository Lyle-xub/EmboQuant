#include <cuda_runtime.h>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/numeric_conversion.h>
#include <cutlass/util/packed_stride.hpp>

namespace {
using namespace cute;
using namespace cutlass::epilogue::fusion;
using E8 = cutlass::float_e4m3_t;
using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Arch = cutlass::arch::Sm100;
using OpClass = cutlass::arch::OpClassTensorOp;
using Tile = Shape<_256,_128,_128>;
using CtaTile = Shape<_128,_128,_128>;
using Cluster = Shape<_2,_1,_1>;
constexpr auto Round = cutlass::FloatRoundStyle::round_to_nearest;

using Scale = Sm90ScalarBroadcast<float>;
using ScaleRound = Sm90EVT<Sm90Compute<cutlass::multiplies, Half, float, Round>, Scale, Sm90AccFetch>;
using Bias = Sm90RowBroadcast<0,CtaTile,Half,float>;
using BiasRound = Sm90EVT<Sm90Compute<cutlass::plus, Half, float, Round>, ScaleRound, Bias>;

template<class Values>
struct WestGelu {
    CUTLASS_DEVICE Values operator()(Values const& values) const {
        Values output;
        CUTLASS_PRAGMA_UNROLL
        for (int i=0;i<Values::kElements;++i) {
            const float x = values[i];
            output[i] = x * .5f * (1.f + tanhf(0.7978845608f * (x + .044715f * x * x * x)));
        }
        return output;
    }
};

using Gelu = Sm90EVT<Sm90Compute<WestGelu,Half,float,Round>,BiasRound>;

template<class Visitor>
int run(const void* a, const void* b, void* d, const void* bias,
        int m, int n, int k, const float* alpha, void* workspace, size_t capacity, cudaStream_t stream) {
    using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<Arch,OpClass,Tile,Cluster,
        cutlass::epilogue::collective::EpilogueTileAuto,float,float,void,Row,8,Half,Row,8,
        cutlass::epilogue::TmaWarpSpecialized2Sm,Visitor>::CollectiveOp;
    using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<Arch,OpClass,E8,Row,16,E8,Col,16,
        float,Tile,Cluster,cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epilogue::SharedStorage)>,
        cutlass::gemm::KernelTmaWarpSpecialized2SmSm100>::CollectiveOp;
    using Impl = cutlass::gemm::kernel::GemmUniversal<Shape<int,int,int,int>,Mainloop,Epilogue,void>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Impl>;
    const auto sa = cutlass::make_cute_packed_stride(typename Impl::StrideA{}, {m,k,1});
    const auto sb = cutlass::make_cute_packed_stride(typename Impl::StrideB{}, {n,k,1});
    const auto sd = cutlass::make_cute_packed_stride(typename Impl::StrideD{}, {m,n,1});
    typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {m,n,k,1},
        {static_cast<const E8*>(a),sa,static_cast<const E8*>(b),sb},
        {{},nullptr,sd,static_cast<Half*>(d),sd}};
    const auto scalar = typename Scale::Arguments{{1.f},{alpha}};
    const auto row = typename Bias::Arguments{static_cast<const Half*>(bias)};
    if constexpr (cute::is_same_v<Visitor,BiasRound>)
        args.epilogue.thread = {{scalar,{},{}},row,{}};
    else
        args.epilogue.thread = {{{scalar,{},{}},row,{}},{}};
    Gemm gemm;
    auto status = gemm.can_implement(args);
    if (status != cutlass::Status::kSuccess) return 0x10000 + int(status);
    const size_t required = Gemm::get_workspace_size(args);
    if (required > capacity) return 0x40000;
    status = gemm.initialize(args,required ? workspace : nullptr,stream);
    if (status != cutlass::Status::kSuccess) return 0x20000 + int(status);
    status = gemm.run(stream);
    return status == cutlass::Status::kSuccess ? 0 : 0x30000 + int(status);
}
}  // namespace

extern "C" int groot_prefix_fused_epilogue(const void* a, const void* b, void* d, const void* bias,
    int m, int n, int k, const float* alpha, int gelu, void* workspace, size_t capacity, cudaStream_t stream) {
    if (!a || !b || !d || !bias || !alpha || m <= 192 || n <= 0 || k <= 0)
        return cudaErrorInvalidValue;
    if (gelu == 0) return run<BiasRound>(a,b,d,bias,m,n,k,alpha,workspace,capacity,stream);
    if (gelu == 1) return run<Gelu>(a,b,d,bias,m,n,k,alpha,workspace,capacity,stream);
    return cudaErrorInvalidValue;
}
