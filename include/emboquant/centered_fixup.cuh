#pragma once
#include "emboquant/centered_lut.cuh"
#include <humming/utils/ptx/tcgen05.cuh>
#include <humming/utils/ptx/barrier.cuh>
#include <humming/utils/ptx/tma.cuh>

// All matrices fit in retired operand stages, even for the 256-token tile.
namespace humming::progressive {
template <int Tokens> struct alignas(1024) CorrectionTile {
    uint32_t beta[128][32], sum[Tokens][32];
};

template <int Tokens> CUDA_INLINE void add_tf32_product(uint32_t tmem, uint64_t a, uint64_t b) {
    constexpr uint32_t desc = (1u << 4) | (2u << 7) | (2u << 10) | ((Tokens / 8) << 17) | (1u << 27);
    asm volatile("{.reg .pred p; setp.eq.u32 p,0,0; tcgen05.mma.cta_group::1.kind::tf32 "
                 "[%0],%1,%2,%3,{%4,%4,%4,%4},p;}" ::"r"(tmem),
                 "l"(a), "l"(b), "r"(desc), "r"(0u)
                 : "memory");
}

template <int P, int Tokens>
CUDA_INLINE void centered_fixup(const MsGemm &g, int m0, int n0, uint32_t tmem, CorrectionTile<Tokens> &tile,
                                uint64_t *done, const half *local_scale, const half *local_neg) {
    int groups = (g.k + 127) / 128, tid = threadIdx.x;
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(cast_smem_ptr_to_uint(done)) : "memory");
    }
    __syncthreads();
    for (int first = 0; first < groups; first += 32) {
        // TF32 multiplication (10 fraction bits) with FP32 accumulation.
        // This extra dot is only ceil(K/128) long, and is issued directly
        // into the same TMEM accumulator as the centered NVFP4 mainloop.
        for (int i = tid; i < (128 + Tokens) * 32; i += blockDim.x) {
            int row = i / 32, c = i % 32, kg = first + c;
            float value = 0.f;
            uint32_t *dst;
            if (row < 128) {
                dst = tile.beta[row];
                if (n0 + row < g.n && kg < groups) {
                    size_t idx = size_t(n0 + row) * groups + kg;
                    value = emboquant::centered::beta<P>(
                        local_scale ? float(local_scale[row * groups + kg])
                                    : float(static_cast<const half *>(g.scales)[idx]),
                        local_neg ? float(local_neg[row * groups + kg])
                                  : float(static_cast<const half *>(g.neg_sz)[idx]));
                }
            } else {
                row -= 128;
                dst = tile.sum[row];
                if (m0 + row < g.m && kg < groups)
                    value = g.fp4_group_sums[size_t(m0 + row) * groups + kg];
            }
            uint32_t tf;
            asm("cvt.rn.tf32.f32 %0,%1;" : "=r"(tf) : "f"(value));
            dst[c ^ ((row & 7) * 4)] = tf;
        }
        tma_fence_async_shared();
        __syncthreads();
        if (tid == 0) {
            tcgen05_fence_after_thread_sync();
            for (int c = 0; c < min(32, groups - first); c += 8)
                add_tf32_product<Tokens>(tmem, tcgen05_smem_desc<128>(tile.beta[0] + c),
                                         tcgen05_smem_desc<128>(tile.sum[0] + c));
            tcgen05_commit(cast_smem_ptr_to_uint(done));
        }
        mbarrier_wait(done, (first / 32) & 1, "TF32 correction timeout");
        tcgen05_fence_after_thread_sync();
        __syncthreads();
    }
}
} // namespace humming::progressive
