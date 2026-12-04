// SPDX-License-Identifier: Apache-2.0
// Adapted from FlashRT fmha_fp16_{strided,causal}.cu. See ../NOTICE.
#include "emboquant/runtime_api.h"
#include <cuda_runtime.h>
#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cute/tensor.hpp"
#include "device/fmha.hpp"
#include "kernel/sm100_fmha_fwd_kernel_tma_warpspecialized.hpp"
#include "collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp"
#include "collective/sm100_fmha_fwd_epilogue_tma_warpspecialized.hpp"
#include "collective/sm100_fmha_load_tma_warpspecialized.hpp"
#include "collective/fmha_fusion.hpp"

namespace {
using namespace cute;
namespace fmha = cutlass::fmha;
using SQ = tuple<int, _1, tuple<tuple<int, int>, int>>;
using SK = tuple<int, _1, tuple<tuple<_0, int>, int>>;
using SL = tuple<_1, tuple<tuple<int, int>, int>>;
using Problem = tuple<int, int, int, tuple<tuple<int, int>, int>>;

template <class E, bool Causal, bool Thor = false, bool WriteLSE = true>
int run(const MsAttention &p, size_t *workspace_size, cudaStream_t stream) {
    using Mask = std::conditional_t<Causal, fmha::collective::CausalMask<false>,
                                    fmha::collective::ResidualMask>;
    using KeyTile = std::conditional_t<Thor, _32, _128>;
    using Main = fmha::collective::Sm100FmhaFwdMainloopTmaWarpspecialized<
        E, float, float, Shape<_256, KeyTile, _128>, SQ, SK, SK, Mask, Shape<_2, _1, _1>, cute::false_type,
        Thor, WriteLSE>;
    using Ep = fmha::collective::Sm100FmhaFwdEpilogueTmaWarpspecialized<
        E, float, typename Main::TileShapePV, SQ, SL>;
    using Sched = std::conditional_t<Causal, fmha::kernel::CausalIndividualTileScheduler,
                                     fmha::kernel::IndividualTileScheduler>;
    using Kernel = fmha::kernel::Sm100FmhaFwdKernelTmaWarpspecialized<Problem, Main, Ep, Sched>;
    using Op = fmha::device::FMHA<Kernel>;
    const int g = p.hq / p.hk, d = p.dim, h = p.hq, hk = p.hk;
    const auto shape = make_tuple(p.sq, p.sk, d, make_tuple(make_tuple(g, hk), p.batch));
    SQ q = make_stride(p.q_stride, _1{}, make_stride(make_stride(d, g * d), p.q_batch_stride));
    SQ o = make_stride(h * d, _1{}, make_stride(make_stride(d, g * d), h * d * p.sq));
    SK k = make_stride(p.k_stride, _1{}, make_stride(make_stride(_0{}, d), p.k_batch_stride));
    int rows = (p.sq + 127) / 128 * 128;
    SL l = make_stride(_1{}, make_stride(make_stride(rows, rows * g), rows * h));
    typename Op::Arguments args{
        shape,
        {{(const E *)p.q, q, (const E *)p.k, k, (const E *)p.v, k}, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f},
        {(E *)p.out, o, p.lse, l},
        {p.device, p.sms}};
    if (Op::can_implement(args) != cutlass::Status::kSuccess)
        return cudaErrorNotSupported;
    auto bytes = Op::get_workspace_size(args);
    if (workspace_size) {
        *workspace_size = bytes;
        return cudaSuccess;
    }
    if (bytes > p.workspace_bytes || (bytes && !p.workspace))
        return cudaErrorInvalidValue;
    Op op;
    if (op.initialize(args, p.workspace, stream) != cutlass::Status::kSuccess)
        return cudaErrorInvalidValue;
    return op.run(stream) == cutlass::Status::kSuccess ? cudaSuccess : cudaErrorLaunchFailure;
}
} // namespace

extern "C" int ms_fmha(const MsAttention *p, size_t *workspace_size, void *stream) {
    if (!p || !p->q || !p->k || !p->v || !p->out || (p->dtype != 2 && !p->lse) || p->batch <= 0 || p->sq <= 0 ||
        p->sk <= 0 || p->hq <= 0 || p->hk <= 0 || p->hq % p->hk || p->dim < 8 || p->dim > 128 ||
        p->dim % 8 || (p->dtype < 0 || p->dtype > 2) || (p->causal && p->sq > p->sk))
        return cudaErrorInvalidValue;
    const int64_t q_row = int64_t(p->hq) * p->dim;
    const int64_t kv_row = int64_t(p->hk) * p->dim;
    const int64_t padded_rows = (int64_t(p->sq) + 127) / 128 * 128;
    if (p->q_stride < q_row || p->k_stride < kv_row || p->q_stride % 8 || p->k_stride % 8 ||
        q_row * p->sq > INT32_MAX || padded_rows * p->hq > INT32_MAX ||
        (p->batch > 1 && (p->q_batch_stride < int64_t(p->sq - 1) * p->q_stride + q_row ||
                          p->k_batch_stride < int64_t(p->sk - 1) * p->k_stride + kv_row ||
                          p->q_batch_stride % 8 || p->k_batch_stride % 8)) ||
        ((reinterpret_cast<uintptr_t>(p->q) | reinterpret_cast<uintptr_t>(p->k) |
          reinterpret_cast<uintptr_t>(p->v) | reinterpret_cast<uintptr_t>(p->out)) &
         15) ||
        (reinterpret_cast<uintptr_t>(p->lse) & 3))
        return cudaErrorInvalidValue;
    auto s = static_cast<cudaStream_t>(stream);
    if (p->dtype == 2) {
        if (!p->lse)
            return p->causal ? run<cutlass::bfloat16_t, true, true, false>(*p, workspace_size, s)
                             : run<cutlass::bfloat16_t, false, true, false>(*p, workspace_size, s);
        return p->causal ? run<cutlass::bfloat16_t, true, true>(*p, workspace_size, s)
                         : run<cutlass::bfloat16_t, false, true>(*p, workspace_size, s);
    }
    if (p->dtype == 0)
        return p->causal ? run<cutlass::half_t, true>(*p, workspace_size, s)
                         : run<cutlass::half_t, false>(*p, workspace_size, s);
    return p->causal ? run<cutlass::bfloat16_t, true>(*p, workspace_size, s)
                     : run<cutlass::bfloat16_t, false>(*p, workspace_size, s);
}
