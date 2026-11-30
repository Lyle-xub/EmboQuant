// Typed bindings for the exact CUDA library selected by the CogACT runner.
#include "python_call.hpp"
#include <cstdint>

struct __nv_bfloat16;
struct __nv_fp8_e4m3;
struct uint2;
struct uint4;
struct CUstream_st;
struct LtPlan;
using BF16 = __nv_bfloat16;
using Stream = CUstream_st*;

extern "C" {
int live_qg128_gains(const unsigned*, const BF16*, const BF16*, float*, int, Stream);
int live_qg128_encode(const unsigned*, const BF16*, const BF16*, const float*, const int*,
                      int*, int*, uint4*, float*, int*, int, Stream);
int thor_cog_fp8_quant(const void*, void*, float*, float*, int, int, float, int, Stream);
int thor_cog_swiglu_bf16(const void*, void*, int, int, Stream);
int cogact_qkvo_gemm(const void*, const void*, void*, int, int, int, const float*, void*, size_t, Stream);
int live_nvfp4_pack(const unsigned*, const BF16*, const BF16*, const int*, int*, uint2*, uint8_t*,
                    int*, int*, int, int, Stream);
int live_nvfp4_padded(const unsigned*, const BF16*, const BF16*, const int*, int*, uint2*, uint8_t*,
                      int*, int*, int, int, int, int, Stream);
int live_fp4_gemm_variant(const void*, const void*, const void*, const void*, void*, int, int,
                         int, int, void*, size_t, const float*, Stream);
size_t live_fp4_workspace(int, int, int, int);
int live_rtx_gains(const unsigned*, const BF16*, const BF16*, float*, int, Stream);
int live_rtx_low(const uint32_t*, const BF16*, const BF16*, const int*, int*, const float*, float*,
                 uint2*, uint8_t*, int*, int*, int, int, Stream);
int live_rtx_activation(const BF16*, int, uint8_t*, uint8_t*, const float*, int, Stream);
int live_rtx_bias_gemm(const void*, const void*, const void*, const void*, const void*, void*,
                       int, int, int, const float*, void*, size_t, Stream);
int pi05_qg128_transcode(const uint32_t*, const BF16*, const BF16*, const float*, uint8_t*, uint8_t*,
                         int, int, int, int, int, int, Stream);
int strict_e4m3_norm(const BF16*, const BF16*, BF16*, float*, uint2*, float*, float, Stream);
int strict_e4m3_gate(const uint4*, const BF16*, uint4*, float*, uint2*, float*, Stream);
int strict_e4m3_lut(BF16*, Stream);
int qg128_port_produce(const void*, const void*, uint8_t*, void*, float*, int, int, int, int, int, Stream);
void rtx_norm_reference(const BF16*, __nv_fp8_e4m3*, float*, int, Stream);
int cogact_pixels(const uint8_t*, const int*, const int*, const float*, uint8_t*, float*, uint8_t*, Stream);
int cogact_decode(const uint32_t*, const BF16*, const BF16*, BF16*, const int*, const int*, int*, int, int, Stream);
int cogact_rope(const BF16*, const BF16*, const BF16*, BF16*, int, int, int, Stream);
int cogact_rope_in_place(BF16*, const BF16*, const BF16*, int, int, int, Stream);
int cogact_rgb(const uint8_t*, const uint8_t*, const float*, float*, int, Stream);
int qg128_zero_extension(void*, void*, const int*, int, int, int, int, int, Stream);
int qg128_cogact_resnorm(const void*, const void*, const void*, const void*, void*, void*,
                         int, int, int, int, int, int, int, int, float, Stream);
int slice_policy_norm(const void*, const void*, const void*, void*, int, int, int, int, int, int, float, int, Stream);
int slice_policy_pointwise(const void*, const void*, void*, int, int, int, int, int, Stream);
int slice_policy_attention(const void*, void*, int, int, int, int, int, float, Stream);
int lt_plan(int, int, int, size_t, const float*, LtPlan**, int*);
int lt_run(LtPlan*, int, const void*, const void*, void*, void*, size_t, Stream);
void lt_destroy(LtPlan*);
}

namespace {

#ifdef QMQ_COGACT_LT
PyObject* create_lt_plan(PyObject*, PyObject* args) {
    int m, n, k;
    PyObject *capacity, *gain;
    if (!PyArg_ParseTuple(args, "iiiOO", &m, &n, &k, &capacity, &gain)) return nullptr;
    const auto bytes = qmq::unbox<size_t>(capacity);
    const auto scale = qmq::unbox<const float*>(gain);
    if (PyErr_Occurred()) return nullptr;

    LtPlan* plan = nullptr;
    int count = 0;
    int status;
    Py_BEGIN_ALLOW_THREADS
    status = lt_plan(m, n, k, bytes, scale, &plan, &count);
    Py_END_ALLOW_THREADS
    PyObject* result = Py_BuildValue("(iKi)", status, reinterpret_cast<unsigned long long>(plan), count);
    if (!result && plan) lt_destroy(plan);
    return result;
}
#endif

#define OP(name) QMQ_ENTRY(#name, name)
PyMethodDef operations[] = {
#ifdef QMQ_COGACT_QG128
    OP(live_qg128_gains), OP(live_qg128_encode),
#endif
#ifdef QMQ_COGACT_ACTIVATION
    OP(thor_cog_fp8_quant),
#endif
#ifdef QMQ_COGACT_SWIGLU
    OP(thor_cog_swiglu_bf16),
#endif
#ifdef QMQ_COGACT_QKVO
    OP(cogact_qkvo_gemm),
#endif
#ifdef QMQ_COGACT_NVFP4
    OP(live_nvfp4_pack),
#endif
#ifdef QMQ_COGACT_NVFP4_PADDED
    OP(live_nvfp4_padded),
#endif
#ifdef QMQ_COGACT_FP4_TILES
    OP(live_fp4_gemm_variant), OP(live_fp4_workspace),
#endif
#ifdef QMQ_COGACT_RTX_LOW
    OP(live_rtx_gains), OP(live_rtx_low), OP(live_rtx_activation), OP(pi05_qg128_transcode),
#endif
#ifdef QMQ_COGACT_RTX_BIAS
    OP(live_rtx_bias_gemm),
#endif
#ifdef QMQ_COGACT_NORM
    OP(strict_e4m3_norm),
#endif
#ifdef QMQ_COGACT_GATE
    OP(strict_e4m3_gate), OP(strict_e4m3_lut), OP(qg128_port_produce),
#endif
#ifdef QMQ_COGACT_NORM_ORACLE
    OP(rtx_norm_reference),
#endif
#ifdef QMQ_COGACT_PIXELS
    OP(cogact_pixels),
#endif
#ifdef QMQ_COGACT_SLICES
    OP(cogact_decode), OP(cogact_rope), OP(cogact_rope_in_place), OP(cogact_rgb),
#endif
#ifdef QMQ_COGACT_PADDING
    OP(qg128_zero_extension),
#endif
#ifdef QMQ_COGACT_ACTION
    OP(qg128_cogact_resnorm),
#endif
#ifdef QMQ_COGACT_POLICY
    OP(slice_policy_norm), OP(slice_policy_pointwise), OP(slice_policy_attention),
#endif
#ifdef QMQ_COGACT_LT
    {"lt_plan", create_lt_plan, METH_VARARGS, nullptr},
    OP(lt_run), OP(lt_destroy),
#endif
    {nullptr, nullptr, 0, nullptr},
};
#undef OP

PyModuleDef module = {PyModuleDef_HEAD_INIT, "_qmq_cogact", nullptr, -1, operations};
}  // namespace

PyMODINIT_FUNC PyInit__qmq_cogact() { return PyModule_Create(&module); }
