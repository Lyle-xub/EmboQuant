#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/sm100_callbacks_tma_warpspecialized.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "cute/tensor.hpp"
#include "kernels/pi05/thor/pi05_sm100_epilogue_nod.hpp"

namespace cutlass::epilogue::fusion {
using namespace cute;

// This store follows FlashRT's SM110a swapped GeGLU thread layout. D uses
// static E4M3 and reproduces the original FP16 GEMM rounding before GeGLU.
struct CompactGateStore {
  struct SharedStorage {};
  struct Arguments {
    uint8_t* out = nullptr;
    float const* down_scale = nullptr;
    int full_hidden = 0;
  };
  using Params = Arguments;
  Params const* params = nullptr;

  CUTLASS_HOST_DEVICE CompactGateStore() {}
  CUTLASS_HOST_DEVICE CompactGateStore(Params const& args, SharedStorage const&) : params(&args) {}

  template<class Shape>
  static constexpr Params to_underlying_arguments(Shape const&, Arguments const& args, void*) { return args; }

  template<class Shape>
  static bool can_implement(Shape const& shape, Arguments const& args) {
    return get<0>(shape) % 256 == 0 && args.out && args.down_scale &&
           args.full_hidden >= get<0>(shape) / 2 && args.full_hidden % 4 == 0;
  }

  template<class Shape>
  static size_t get_workspace_size(Shape const&, Arguments const&) { return 0; }

  template<class Shape>
  static cutlass::Status initialize_workspace(Shape const&, Arguments const&, void*, cudaStream_t,
                                               CudaHostAdapter* = nullptr) {
    return cutlass::Status::kSuccess;
  }

  CUTLASS_DEVICE bool is_producer_load_needed() const { return false; }
  CUTLASS_DEVICE bool is_C_load_needed() const { return false; }

  template<class... Types>
  CUTLASS_DEVICE auto get_producer_load_callbacks(ProducerLoadArgs<Types...> const&) {
    return EmptyProducerLoadCallbacks{};
  }

  template<class Coord>
  struct Store : EmptyConsumerStoreCallbacks {
    CUTLASS_DEVICE Store(Coord coords, Params const* params, int row, int col, int tokens)
        : coords(coords), params(params), row(row), col(col), tokens(tokens) {}

    Coord coords;
    Params const* params;
    int row;
    int col;
    int tokens;

    template<class Acc, class Value, int Size>
    CUTLASS_DEVICE auto visit(Array<Acc, Size> const&, int epi_v, int epi_m, int epi_n,
                              Array<Value, Size> const& values) {
      static_assert(Size == 32, "Expected the swapped SM110a 32-element fragment");
      auto pred = coords(_, _, _, epi_m, epi_n);
      auto c0 = pred(epi_v * Size);
      const int m0 = row + static_cast<int>(get<0>(c0));
      const int n0 = col + static_cast<int>(get<1>(c0));
      const unsigned lane = threadIdx.x & 31;
      const unsigned lane_group = lane >> 2;
      if ((m0 & 31) != static_cast<int>(lane_group)) { __trap(); }
#ifndef THOR_COMPACT_SCALAR_STORE
      const int warp_row = m0 - static_cast<int>(lane_group);
#endif
      const float inv_scale = 1.0f / fmaxf(*params->down_scale, 1e-12f);

      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 4; ++i) {
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < 4; ++j) {
          CUTLASS_PRAGMA_UNROLL
          for (int t = 0; t < 2; ++t) {
            const int idx = 16 * (i >> 1) + 4 * j + 2 * (i & 1) + t;
            const float own = static_cast<float>(values[idx]);
            const float partner = __shfl_xor_sync(0xffffffffu, own, 4);
            const int token = n0 + 8 * j + t;
#ifdef THOR_COMPACT_SCALAR_STORE
            if ((lane_group & 1) == 0 && token < tokens) {
              const float z = -1.5957691216057308f * own * (1.0f + 0.044715f * own * own);
              const float gelu = own / (1.0f + __expf(z));
              const __nv_fp8_e4m3 encoded(fminf(fmaxf(gelu * partner * inv_scale, -448.f), 448.f));
              auto* dst = params->out + static_cast<int64_t>(token) * params->full_hidden + m0 / 2 + 4 * i;
              *dst = encoded.__x;
            }
#else
            const float gate = (lane_group & 1) == 0 ? own : partner;
            const float up = (lane_group & 1) == 0 ? partner : own;
            const float z = -1.5957691216057308f * gate * (1.0f + 0.044715f * gate * gate);
            const float gelu = gate / (1.0f + __expf(z));
            const __nv_fp8_e4m3 encoded(fminf(fmaxf(gelu * up * inv_scale, -448.f), 448.f));
            const unsigned raw = encoded.__x;
            const unsigned b1 = __shfl_down_sync(0xffffffffu, raw, 8);
            const unsigned b2 = __shfl_down_sync(0xffffffffu, raw, 16);
            const unsigned b3 = __shfl_down_sync(0xffffffffu, raw, 24);
            if (lane_group == 0 && token < tokens) {
              auto* dst = params->out + static_cast<int64_t>(token) * params->full_hidden + warp_row / 2 + 4 * i;
              *reinterpret_cast<uint32_t*>(dst) = raw | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
#endif
          }
        }
      }
      Array<cutlass::half_t, Size> unused;
      unused.clear();
      return unused;
    }
  };

  template<bool ReferenceSrc, class... Types>
  CUTLASS_DEVICE auto get_consumer_store_callbacks(ConsumerStoreArgs<Types...> const& args) {
    auto [m, n, k, l] = args.problem_shape_mnkl;
    return Store<decltype(args.tCcD)>(args.tCcD, params,
        m - static_cast<int>(get<0>(args.residue_tCcD)),
        n - static_cast<int>(get<1>(args.residue_tCcD)), n);
  }
};

struct CompactGate : LinearCombination<cutlass::half_t, float, cutlass::half_t, float> {};
using CompactGateEVT = Sm90EVT<CompactGateStore,
    Sm90LinearCombination<cutlass::half_t, float, cutlass::half_t, float>>;

template<int StagesC, int StagesD, int FragmentSize, bool ReuseSmemC, bool DelayTmaStore,
         class CtaTile, class EpiTile>
struct FusionCallbacks<Sm100TmaWarpSpecialized<StagesC, StagesD, FragmentSize, ReuseSmemC, DelayTmaStore>,
                       CompactGate, CtaTile, EpiTile> : CompactGateEVT {
  using Operation = CompactGate;
  using CompactGateEVT::CompactGateEVT;

  struct Arguments {
    float alpha = 1.0f;
    CompactGateStore::Arguments store;

    operator typename CompactGateEVT::Arguments() const {
      return {{{0.0f}, {}, {{alpha}, {}, {}}, {}}, store};
    }
  };
};
}

namespace {
using namespace cute;
using Arch = cutlass::arch::Sm100;
using Op = cutlass::arch::OpClassTensorOp;
using E8 = cutlass::float_e4m3_t;
using E16 = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Tile = Shape<_256, _64, _128>;
using Cluster = Shape<_2, _1, _1>;

using BaseEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    Arch, Op, Tile, Cluster, cutlass::epilogue::collective::EpilogueTileAuto,
    float, float, void, Col, 8, E16, Col, 8, cutlass::epilogue::TmaWarpSpecialized2Sm,
    cutlass::epilogue::fusion::CompactGate>::CollectiveOp;

template<class T> struct NoD;
template<int StagesC, int StagesD, int FragmentSize, bool ReuseSmemC, bool DelayTmaStore, class... Rest>
struct NoD<cutlass::epilogue::collective::CollectiveEpilogue<
    cutlass::epilogue::Sm100TmaWarpSpecialized<StagesC, StagesD, FragmentSize, ReuseSmemC, DelayTmaStore>,
    Rest...>> {
  using Type = cutlass::epilogue::collective::CollectiveEpilogueNoD<
      StagesC, StagesD, FragmentSize, ReuseSmemC, DelayTmaStore, Rest...>;
};

using Epilogue = typename NoD<BaseEpilogue>::Type;
static_assert(sizeof(Epilogue::SharedStorage) == sizeof(BaseEpilogue::SharedStorage));
using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    Arch, Op, E8, Row, 16, E8, Col, 16, float, Tile, Cluster,
    cutlass::gemm::collective::StageCountAutoCarveout<sizeof(Epilogue::SharedStorage)>,
    cutlass::gemm::KernelTmaWarpSpecialized2SmSm100>::CollectiveOp;
using Impl = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Mainloop, Epilogue, void>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Impl>;
}

extern "C" int thor_2sm_compact_gate(const void* activation, const void* weights, void* compact,
                                      void* dummy, const float* down_scale, int tokens, int columns,
                                      int hidden, int k, float alpha, void* workspace, size_t size,
                                      cudaStream_t stream) {
  if (!activation || !weights || !compact || !dummy || !down_scale || tokens <= 0 || columns <= 0 ||
      columns % 256 || hidden < columns / 2 || hidden % 4 || k % 128) {
    return cudaErrorInvalidValue;
  }
  auto sa = cutlass::make_cute_packed_stride(Impl::StrideA{}, {columns, k, 1});
  auto sb = cutlass::make_cute_packed_stride(Impl::StrideB{}, {tokens, k, 1});
  auto sd = cutlass::make_cute_packed_stride(Impl::StrideD{}, {columns, tokens, 1});
  Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm, {columns, tokens, k, 1},
      {static_cast<const E8*>(weights), sa, static_cast<const E8*>(activation), sb},
      {{alpha, {static_cast<uint8_t*>(compact), down_scale, hidden}}, nullptr, sd, static_cast<E16*>(dummy), sd}};
  Gemm gemm;
  auto rc = gemm.can_implement(args);
  if (rc != cutlass::Status::kSuccess) return 0x10000 + int(rc);
  const auto required = Gemm::get_workspace_size(args);
  if (required > size) return 0x40000;
  rc = gemm.initialize(args, required ? workspace : nullptr, stream);
  if (rc != cutlass::Status::kSuccess) return 0x20000 + int(rc);
  rc = gemm.run(stream);
  return rc == cutlass::Status::kSuccess ? 0 : 0x30000 + int(rc);
}
