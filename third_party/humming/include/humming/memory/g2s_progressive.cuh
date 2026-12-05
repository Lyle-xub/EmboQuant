// Adapted from vllm-project/humming memory/g2s_pipeline.cuh. Apache-2.0.
// The producer advances one QG128 stripe for each K warp.  Each stage
// retains separate plane slots and copies only the prefix selected on device.
#pragma once

#include <humming/utils/ptx/barrier.cuh>
#include <humming/utils/ptx/legacy_load.cuh>
#include "emboquant/api.h"
#include "emboquant/slice_format.cuh"

namespace humming::progressive {

template<int NW, int KW, int Stages, int LoadThreads>
struct Pipeline {
    static constexpr int MathThreads = NW * KW * 32;
    static constexpr int Bytes = NW * KW * 256;
    struct Storage {
        alignas(16) uint8_t planes[Stages][4][Bytes];
        uint64_t full[Stages], free[Stages];
    };

    static __device__ void init(Storage& sm) {
        if (threadIdx.x < Stages) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::
                "r"(cast_smem_ptr_to_uint(&sm.full[threadIdx.x])), "r"(LoadThreads) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::
                "r"(cast_smem_ptr_to_uint(&sm.free[threadIdx.x])), "r"(NW*KW) : "memory");
        }
        mbarrier_init_sync<false>();
    }

    template<int P, int KnownGroups>
    static __device__ void produce(Storage& sm, MsGemm const& g, int n0) {
        const int tid = threadIdx.x - MathThreads;
        const int groups = KnownGroups ? KnownGroups : (g.k + 127) / 128;
        const size_t stride = emboquant::plane_stride(emboquant::effective_plane_rows(g.n, g.plane_rows), groups);
        const auto* src = static_cast<const uint8_t*>(g.planes);
        for (int group = 0, iter = 0; group < groups; group += KW, ++iter) {
            int stage = iter % Stages;
            if (iter >= Stages) mbarrier_wait(&sm.free[stage], (iter / Stages - 1) & 1);
            #pragma unroll
            for (int slot = 0; slot < (Bytes/16 + LoadThreads-1)/LoadThreads; ++slot) {
                int i = slot * LoadThreads + tid;
                if (i >= Bytes/16) continue;
                int n = n0 + 8*(i/(KW*16)), kg = group + (i/16)%KW;
                bool valid = n < g.n && kg < groups;
                size_t offset = valid ? (size_t(n/8)*groups + kg)*256 + 16*(i%16) : 0;
                #pragma unroll
                for (int p = 0; p < P; ++p) {
                    auto* dst = reinterpret_cast<int4*>(sm.planes[stage][p]) + i;
                    auto* addr = reinterpret_cast<const int4*>(src + p*stride + offset);
                    legacy_load_zfill<true>(addr, dst, valid);
                }
            }
            cp_async_commit_mbarrier(&sm.full[stage]);
        }
    }
};

}  // namespace humming::progressive
