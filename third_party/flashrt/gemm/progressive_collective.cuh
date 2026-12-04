// Adapted from FlashRT csrc/gemm/fp4/cutlass_fp4_gemm_variants.cu and
// csrc/quantize/quantize_fp4_sfa_bf16.cu. See ../LICENSE and ../NOTICE.
// Changes: accept QG128 affine endpoints and quantize on chip, retain the
// K128 accumulation tile but split the weight-copy and UMMA-ready pipelines.
#pragma once
#include <cute/arch/mma_sm100_umma.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cutlass/arch/barrier.h>
#include <cuda_fp8.h>

namespace flash_rt::fp4::progressive {

template <int Group, int N> struct Variant {
    using ElementA = cutlass::float_e2m1_t;
    using ElementB = cutlass::float_e2m1_t;
    using ElementAccumulator = float;
    using ScaleFactor = cutlass::float_ue4m3_t;
    static constexpr int M = Group * 128;
    static constexpr int K = 128;
    using Mma = std::conditional_t<
        Group == 1,
        cute::SM100_MMA_MXF4_SS<ElementA, ElementB, ElementAccumulator, ScaleFactor, M, N, 16,
                                cute::UMMA::Major::K, cute::UMMA::Major::K>,
        cute::SM100_MMA_MXF4_2x1SM_SS<ElementA, ElementB, ElementAccumulator, ScaleFactor, M, N, 16,
                                      cute::UMMA::Major::K, cute::UMMA::Major::K>>;
    __device__ static void issue(uint32_t tmem, uint64_t a, uint64_t b, uint32_t sa, uint32_t sb,
                                 bool accumulate) {
        constexpr uint32_t idesc = (1u << 7) | (1u << 10) | ((N / 8) << 17) | ((M / 128) << 27);
        Mma::fma(a, b, tmem, static_cast<uint32_t>(accumulate), uint64_t(idesc) << 32, sa, sb);
    }
};

// FlashRT's per-block scale selection and one reciprocal shared by packed
// E2M1 conversions, adapted to the representable QG128 affine interval.
__device__ inline float scale_inverse(float amax, uint8_t &bits) {
    float desired = fmaxf(amax * (1.f / 6.f), 0x1p-9f);
    __nv_fp8_e4m3 bs_q(desired);
    bits = bs_q.__x;
    float inv;
    asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(inv) : "f"(float(bs_q)));
    return inv;
}

} // namespace flash_rt::fp4::progressive
