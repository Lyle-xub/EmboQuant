// Typed linkage to the optional SM120 upstream consumer libraries.
#include "python_call.hpp"
#include <cstdint>

struct CUstream_st;
struct __nv_bfloat16;
using Stream = CUstream_st*;

namespace flash_rt {
namespace gemm {
int nvfp4_gemm_bias_res_bf16out_sm120(const void*, const void*, const void*, const void*, const void*,
                                     const void*, void*, int, int, int, const float*, float, int, Stream);
}
namespace nvfp4_prefill {
int quant(const __nv_bfloat16*, int, std::uint8_t*, std::uint8_t*, const float*, int, int, Stream);
}
namespace nvfp4_skinny {
int config_count();
int config_k_chunk(int);
bool config_supports(int, int, int);
int gemm(const void*, const void*, const void*, const void*, float*, int, int, int, int, bool, Stream);
int gemm_bf16_act(const __nv_bfloat16*, const float*, const void*, const void*, float*,
                  int, int, int, int, bool, Stream);
int pack_weight(const std::uint8_t*, const std::uint8_t*, std::uint8_t*, std::uint8_t*, int, int, Stream);
}
namespace pi05_dec_skinny {
int config_count();
int config_k_chunk(int);
bool config_supports(int, int, int);
int gemm(const void*, const void*, float*, int, int, int, int, bool, Stream);
int gemm_bf16_act(const __nv_bfloat16*, const float*, const void*, float*, int, int, int, int, bool, Stream);
}
}  // namespace flash_rt

using namespace flash_rt;
static PyMethodDef operations[] = {
#ifdef QMQ_SM120_NVFP4
#ifdef QMQ_SM120_PREFILL
    QMQ_ENTRY("nvfp4_gemm", gemm::nvfp4_gemm_bias_res_bf16out_sm120),
    QMQ_ENTRY("nvfp4_quantize", nvfp4_prefill::quant),
#endif
    QMQ_ENTRY("nvfp4_skinny_gemm", nvfp4_skinny::gemm),
    QMQ_ENTRY("nvfp4_skinny_gemm_bf16", nvfp4_skinny::gemm_bf16_act),
    QMQ_ENTRY("nvfp4_skinny_pack", nvfp4_skinny::pack_weight),
    QMQ_ENTRY("nvfp4_config_count", nvfp4_skinny::config_count),
    QMQ_ENTRY("nvfp4_config_chunk", nvfp4_skinny::config_k_chunk),
    QMQ_ENTRY("nvfp4_config_supports", nvfp4_skinny::config_supports),
#endif
#ifdef QMQ_SM120_FP8
    QMQ_ENTRY("fp8_skinny_gemm", pi05_dec_skinny::gemm),
    QMQ_ENTRY("fp8_skinny_gemm_bf16", pi05_dec_skinny::gemm_bf16_act),
    QMQ_ENTRY("fp8_config_count", pi05_dec_skinny::config_count),
    QMQ_ENTRY("fp8_config_chunk", pi05_dec_skinny::config_k_chunk),
    QMQ_ENTRY("fp8_config_supports", pi05_dec_skinny::config_supports),
#endif
    {nullptr, nullptr, 0, nullptr},
};

static PyModuleDef module = {PyModuleDef_HEAD_INIT, "_qmq_sm120", nullptr, -1, operations};

PyMODINIT_FUNC PyInit__qmq_sm120() { return PyModule_Create(&module); }
