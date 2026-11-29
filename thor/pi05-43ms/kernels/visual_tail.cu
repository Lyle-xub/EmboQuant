#include <cuda_runtime.h>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/numeric_conversion.h>
#include <cutlass/util/packed_stride.hpp>

namespace thor_visual {
using namespace cute;
using namespace cutlass::epilogue::fusion;
using E8 = cutlass::float_e4m3_t;
using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Arch = cutlass::arch::Sm100;
using OpClass = cutlass::arch::OpClassTensorOp;
using Tile = Shape<_256, _128, _128>;
using CtaTile = Shape<_128, _128, _128>;
using Cluster = Shape<_2, _1, _1>;
constexpr auto Round = cutlass::FloatRoundStyle::round_to_nearest;

// Preserve both materialized FP16 rounding points in the original path. The
// multiply rounds to half before any addition, and CUTLASS rounds the tail
// result to half before storing it. All intervening operations use float.
using ScaleAndRound = Sm90EVT<Sm90Compute<cutlass::multiplies, Half, float, Round>,
                              Sm90ScalarBroadcast<float>, Sm90AccFetch>;
using Bias = Sm90RowBroadcast<0, CtaTile, Half, float>;
using AddBias = Sm90EVT<Sm90Compute<cutlass::plus, float, float, Round>, ScaleAndRound, Bias>;

template <class Values>
struct OriginalGelu {
  CUTLASS_DEVICE Values operator()(Values const& values) const {
    Values result;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < Values::kElements; ++i) {
      const float q = values[i];
      const float z = 0.7978845608028654f * q * (1.f + 0.044715f * q * q);
      result[i] = 0.5f * q * (1.f + tanhf(z));
    }
    return result;
  }
};

using AddBiasAndRound = Sm90EVT<Sm90Compute<cutlass::plus, Half, float, Round>, ScaleAndRound, Bias>;
using Gelu = Sm90EVT<Sm90Compute<OriginalGelu, Half, float, Round>, AddBias>;
using Residual = Sm90EVT<Sm90Compute<cutlass::plus, Half, float, Round>, AddBias, Sm90SrcFetch<Half>>;

template <class Visitor, class C>
int run(const void* a, const void* b, void* d, const void* bias,
        int m, int n, int k, float alpha, void* workspace, size_t bytes, cudaStream_t stream) {
  using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      Arch, OpClass, Tile, Cluster, cutlass::epilogue::collective::EpilogueTileAuto,
      float, float, C, Row, 8, Half, Row, 8,
      cutlass::epilogue::TmaWarpSpecialized2Sm, Visitor>::CollectiveOp;
  using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      Arch, OpClass, E8, Row, 16, E8, Col, 16, float, Tile, Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epilogue::SharedStorage)>,
      cutlass::gemm::KernelTmaWarpSpecialized2SmSm100>::CollectiveOp;
  using Impl = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Mainloop, Epilogue, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Impl>;

  const auto sa = cutlass::make_cute_packed_stride(typename Impl::StrideA{}, {m, k, 1});
  const auto sb = cutlass::make_cute_packed_stride(typename Impl::StrideB{}, {n, k, 1});
  const auto sd = cutlass::make_cute_packed_stride(typename Impl::StrideD{}, {m, n, 1});
  const auto* c = cute::is_void_v<C> ? nullptr : d;
  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k, 1},
      {static_cast<const E8*>(a), sa, static_cast<const E8*>(b), sb},
      {{}, static_cast<const C*>(c), sd, static_cast<Half*>(d), sd}};
  const auto bias_args = typename Bias::Arguments{static_cast<const Half*>(bias)};
  if constexpr (cute::is_same_v<Visitor, AddBiasAndRound>) {
    args.epilogue.thread = {{{{alpha}}, {}, {}}, bias_args, {}};
  } else if constexpr (cute::is_same_v<Visitor, Gelu>) {
    args.epilogue.thread = {{{{{alpha}}, {}, {}}, bias_args, {}}, {}};
  } else {
    args.epilogue.thread = {{{{{alpha}}, {}, {}}, bias_args, {}}, {}, {}};
  }

  Gemm gemm;
  auto status = gemm.can_implement(args);
  if (status != cutlass::Status::kSuccess) return 0x10000 + int(status);
  const size_t required = Gemm::get_workspace_size(args);
  if (required > bytes) return 0x40000;
  status = gemm.initialize(args, required ? workspace : nullptr, stream);
  if (status != cutlass::Status::kSuccess) return 0x20000 + int(status);
  status = gemm.run(stream);
  return status == cutlass::Status::kSuccess ? 0 : 0x30000 + int(status);
}
}  // namespace thor_visual

extern "C" int thor_2sm_visual_tail(const void* a, const void* b, void* d, const void* bias,
                                    int m, int n, int k, float alpha, int op,
                                    void* workspace, size_t bytes, cudaStream_t stream) {
  using namespace thor_visual;
  if (!a || !b || !d || !bias || m <= 0 || n <= 0 || k <= 0) return cudaErrorInvalidValue;
  switch (op) {
    case 0: return run<AddBiasAndRound, void>(a, b, d, bias, m, n, k, alpha, workspace, bytes, stream);
    case 1: return run<Gelu, void>(a, b, d, bias, m, n, k, alpha, workspace, bytes, stream);
    case 2: return run<Residual, Half>(a, b, d, bias, m, n, k, alpha, workspace, bytes, stream);
    default: return cudaErrorInvalidValue;
  }
}
