#include "emboquant/api.h"
#include "emboquant/common.cuh"
#include <cuda_runtime_api.h>

int ms_launch_skinny(const MsGemm &, cudaStream_t);
int ms_launch_umma(const MsGemm &, cudaStream_t);

int ms_launch_humming_umma(const MsGemm &, cudaStream_t);
int ms_launch_tma(const MsGemm &, cudaStream_t);
int ms_launch_humming(const MsGemm &, cudaStream_t);

int ms_launch_persistent(const MsGemm&, cudaStream_t);
int ms_launch_centered(const MsGemm&, cudaStream_t);
int ms_launch_mxf8(const MsGemm&, cudaStream_t);
int ms_launch_persistent_i8(const MsGemm&, cudaStream_t);
int ms_launch_accurate(const MsGemm&, cudaStream_t);
int ms_launch_quad(const MsGemm&, cudaStream_t);
int ms_launch_down_stream_k(const MsGemm&, cudaStream_t);
int ms_launch_persistent_register_nvfp4(const MsGemm&, cudaStream_t);
int ms_launch_persistent_flip(const MsGemm&, cudaStream_t);
int ms_launch_register_nvfp4(const MsGemm&, cudaStream_t);

extern "C" uint32_t ms_abi_version() { return 6; }
extern "C" const char *ms_error_string(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}

extern "C" int ms_gemm(const MsGemm *a, void *stream) {
    if (!a || a->m <= 0 || a->n <= 0 || a->k <= 0 || !a->route ||
        !a->planes || !a->scales || !a->neg_sz || !a->out ||
        a->plane_rows < 0 || (a->plane_rows > 0 && a->plane_rows < a->n) ||
        a->engine < 0 || a->engine > 71 || a->engine == 24 || a->cta_group < 1 || a->cta_group > 2)
        return cudaErrorInvalidValue;
    using emboquant::aligned;
    if (!aligned(a->route, 4) || !aligned(a->out, 2) ||
        !aligned(a->planes, 16) || !aligned(a->scales, 2) || !aligned(a->neg_sz, 2) ||
        !aligned(a->bias, 2) || !aligned(a->residual, 2)) return cudaErrorInvalidValue;
    auto s = static_cast<cudaStream_t>(stream);
    const bool rounded_residual = a->activation == MS_EPILOGUE_BF16_RESIDUAL;
    const bool unary_act = a->activation == 1 || a->activation == 2 ||
                           a->activation == MS_EPILOGUE_GELU_TANH;
    if (rounded_residual &&
        (!a->residual || !(a->engine == 8 || a->engine == 17 || a->engine == 23 ||
                           a->engine == 68 || a->engine == 69)))
        return cudaErrorInvalidValue;
    if (a->engine == 8 || a->engine == 9 || a->engine == 11) {
        const bool layout_ok = a->engine == 9 ? a->fp8_layout == 0 :
                               (a->fp8_layout == 3 || a->fp8_layout == 5);
        const bool act_ok = !a->activation || (a->engine == 8 && (rounded_residual || unary_act));
        if (!layout_ok || !a->fp8 || !a->row_scale || !act_ok ||
            (a->engine == 9 && (a->cta_group != 1 || !aligned(a->fp8_group_sums, 4))) ||
            !aligned(a->fp8, 16) || !aligned(a->row_scale, 4))
            return cudaErrorInvalidValue;
        if (a->engine == 11) return ms_launch_persistent_i8(*a, s);
        if (a->engine == 9) return ms_launch_mxf8(*a, s);
        return ms_launch_accurate(*a, s);
    }
    const bool quad = a->engine == 10 || a->engine == 13 || a->engine == 17 || a->engine == 23 ||
                      a->engine == 68 || a->engine == 69;
    const bool humming = a->engine == 3 || a->engine == 14;
    if (quad || humming || a->engine == 1 || (a->engine == 0 && a->m <= 64)) {
        if (((a->engine == 0 || a->engine == 1) && a->m > 64) || !a->fp8 || !a->row_scale ||
            (a->activation && !unary_act && !rounded_residual)) return cudaErrorInvalidValue;
        if (!aligned(a->fp8, a->fp8_layout ? 16 : 4) || !aligned(a->row_scale, 4) ||
            !aligned(a->fp8_group_sums, 4) || !aligned(a->workspace, 4))
            return cudaErrorInvalidValue;
        if (quad) return ms_launch_quad(*a,s);
        return humming ? ms_launch_humming(*a,s) : ms_launch_skinny(*a, s);
    }
    if (!a->fp4 || !a->sfa || !a->palette || (a->activation && !unary_act))
        return cudaErrorInvalidValue;
    if (!aligned(a->fp4, 16) || !aligned(a->sfa, 4)) return cudaErrorInvalidValue;
    if (a->engine == 12 || a->engine == 15 || a->engine == 16 || (a->engine >= 18 && a->engine <= 22) || a->engine >= 25) {
        if (!a->fp4_group_sums || !aligned(a->fp4_group_sums, a->engine == 64 ? 16 : 4))
            return cudaErrorInvalidValue;
        if ((a->engine >= 27 && a->engine <= 30) || a->engine == 34 || a->engine == 37 ||
            a->engine == 39 || a->engine == 41 || a->engine == 44 || a->engine == 46 ||
            a->engine == 48 || a->engine == 52 || a->engine == 57 || a->engine == 61 || a->engine == 65) {
            if (a->activation) return cudaErrorInvalidValue;
            return ms_launch_persistent_flip(*a, s);
        }
        if (a->engine == 70) {
            if (a->activation) return cudaErrorInvalidValue;
            return ms_launch_down_stream_k(*a, s);
        }
        if (a->engine == 71 && a->m != 512 && !(a->m >= 513 && a->m <= 544))
            return ms_launch_persistent_register_nvfp4(*a, s);
        if (a->engine == 21 || a->engine == 22 || a->engine == 26 || a->engine == 35 ||
            a->engine == 40 || a->engine == 43 || a->engine == 45 || a->engine == 50 || a->engine == 51 ||
            a->engine == 66 || a->engine == 55 || a->engine == 56 || a->engine == 59 || a->engine == 62)
            return ms_launch_persistent_register_nvfp4(*a, s);
        return ms_launch_register_nvfp4(*a, s);
    }
    if (a->activation) return cudaErrorInvalidValue;
    if (a->engine == 6) return ms_launch_persistent(*a,s);
    if (a->engine == 7) return ms_launch_centered(*a,s);
    if (a->engine == 5) return a->cta_group == 1 ? ms_launch_humming_umma(*a, s) : cudaErrorInvalidValue;
    return a->engine == 4 ? ms_launch_tma(*a,s) : ms_launch_umma(*a, s);
}

extern "C" int ms_gemm_round_residual(const MsGemm *a, void *stream) {
    if (!a || a->activation) return cudaErrorInvalidValue;
    MsGemm args = *a;
    args.activation = MS_EPILOGUE_BF16_RESIDUAL;
    return ms_gemm(&args, stream);
}
