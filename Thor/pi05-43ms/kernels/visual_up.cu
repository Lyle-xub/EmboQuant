#include <cuda_runtime.h>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/numeric_conversion.h>
#include <cutlass/util/packed_stride.hpp>

namespace thor_visual_up {
using namespace cute;
using namespace cutlass::epilogue::fusion;
using E4M3 = cutlass::float_e4m3_t;
using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Arch = cutlass::arch::Sm100;
using OpClass = cutlass::arch::OpClassTensorOp;
using Tile = Shape<_256, _128, _128>;
using CtaTile = Shape<_128, _128, _128>;
using Cluster = Shape<_2, _1, _1>;
constexpr auto Round = cutlass::FloatRoundStyle::round_to_nearest;

using ScaleAndRound = Sm90EVT<Sm90Compute<cutlass::multiplies, Half, float, Round>,
                              Sm90ScalarBroadcast<float>, Sm90AccFetch>;
using Bias = Sm90RowBroadcast<0, CtaTile, Half, float>;
using AddBias = Sm90EVT<Sm90Compute<cutlass::plus, float, float, Round>, ScaleAndRound, Bias>;

template <class Values>
struct VisionGeluFp8Clamp {
  CUTLASS_DEVICE Values operator()(Values const& values) const {
    cutlass::NumericConverter<Half, float, Round> to_half;
    Values result;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < Values::kElements; ++i) {
      const float q = values[i];
      const float z = 0.7978845608028654f * q * (1.f + 0.044715f * q * q);
      const float gelu_half = float(to_half(0.5f * q * (1.f + tanhf(z))));
      // SigLIP uses the immutable unit scale for this consumer. Preserve the
      // second FP16 rounding and original clamp/NaN behavior before casting.
      result[i] = fminf(fmaxf(gelu_half, -448.f), 448.f);
    }
    return result;
  }
};

using Compact = Sm90EVT<Sm90Compute<VisionGeluFp8Clamp, E4M3, float, Round>, AddBias>;
using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    Arch, OpClass, Tile, Cluster, cutlass::epilogue::collective::EpilogueTileAuto,
    float, float, void, Row, 16, E4M3, Row, 16,
    cutlass::epilogue::TmaWarpSpecialized2Sm, Compact>::CollectiveOp;
using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    Arch, OpClass, E4M3, Row, 16, E4M3, Col, 16, float, Tile, Cluster,
    cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epilogue::SharedStorage)>,
    cutlass::gemm::KernelTmaWarpSpecialized2SmSm100>::CollectiveOp;
using Impl = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Mainloop, Epilogue, void>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Impl>;
}  // namespace thor_visual_up

extern "C" int thor_2sm_visual_up_fp8(const void* a, const void* b, void* d, const void* bias,
                                     float alpha, void* workspace, size_t bytes, cudaStream_t stream) {
  using namespace thor_visual_up;
  if (!a || !b || !d || !bias) return cudaErrorInvalidValue;
  constexpr int m = 512;
  constexpr int n = 4304;
  constexpr int k = 1152;
  const auto sa = cutlass::make_cute_packed_stride(Impl::StrideA{}, {m, k, 1});
  const auto sb = cutlass::make_cute_packed_stride(Impl::StrideB{}, {n, k, 1});
  const auto sd = cutlass::make_cute_packed_stride(Impl::StrideD{}, {m, n, 1});
  Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k, 1},
      {static_cast<const E4M3*>(a), sa, static_cast<const E4M3*>(b), sb},
      {{}, nullptr, sd, static_cast<E4M3*>(d), sd}};
  args.epilogue.thread = {{{{{alpha}}, {}, {}}, Bias::Arguments{static_cast<const Half*>(bias)}, {}}, {}};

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
