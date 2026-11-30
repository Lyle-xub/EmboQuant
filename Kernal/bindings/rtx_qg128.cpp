// Typed RTX QG128 projection bindings, linked to each selected native library.
#include "python_call.hpp"
#include <cstdint>

struct __nv_bfloat16;
struct __half;
struct CUstream_st;
using bf16 = __nv_bfloat16;
using Stream = CUstream_st*;

extern "C" {
int pi05_qg128_transcode(const uint32_t*, const bf16*, const bf16*, const float*, uint8_t*,
                        uint8_t*, int, int, int, int, int, int, Stream);
int pi05_qg128_gate_band_transcode(const uint32_t*, const bf16*, const bf16*, const float*,
                                  uint8_t*, int, int, int, int, int, Stream);
int qg128_device_depth_fp8(const uint32_t*, const bf16*, const bf16*, const float*, uint8_t*,
                          float*, const int*, int*, int, int, int, int, Stream);
int qg128_native_reduce(const float*, const float*, const float*, const bf16*, bf16*,
                        int, int, int, Stream);
int qg128_native_finish(const bf16*, bf16*, const bf16*, int, int, int, Stream);
int qg128_cogact_resnorm(const void*, const void*, const void*, const void*, void*, void*,
                         int, int, int, int, int, int, int, int, float, Stream);
int qg128_groot_epilogue(const bf16*, const __half*, __half*, int, int, bool, Stream);
int qg128_groot_qkv(const bf16*, const bf16*, const bf16*, const __half*, const __half*,
                    const __half*, __half*, __half*, __half*, int, int, Stream);
int qg128_swiglu_band(const bf16*, bf16*, float*, int, int, int, int, Stream);
int qg128_swiglu_packet(const bf16*, const float*, float*, uint8_t*, int, Stream);
int qg128_port_produce(const void*, const void*, uint8_t*, void*, float*, int, int, int,
                       int, int, Stream);
int qg128_port_resnorm(const void*, const void*, const void*, const void*, const void*,
                       const void*, const void*, void*, void*, int, int, int, int, float, Stream);
int qg128_port_split_resnorm(const void*, const float*, const float*, const float*, const bf16*,
                             const void*, const void*, const void*, const void*, const void*, void*,
                             void*, int, int, int, int, float, Stream);
int qg128_groot_bf16_resnorm(void*, const void*, const void*, const void*, const void*,
                             void*, int, int, float, Stream);
int cudaGetLastError();
}

namespace {

PyMethodDef ops[] = {
#ifdef QMQ_RTX_QG128_TRANSCODE
    QMQ_ENTRY("pi05_qg128_transcode", pi05_qg128_transcode),
    QMQ_ENTRY("pi05_qg128_gate_band_transcode", pi05_qg128_gate_band_transcode),
#endif
#ifdef QMQ_RTX_QG128_DEPTH
    QMQ_ENTRY("qg128_device_depth_fp8", qg128_device_depth_fp8),
#endif
#ifdef QMQ_RTX_QG128_GLUE
    QMQ_ENTRY("qg128_native_reduce", qg128_native_reduce),
    QMQ_ENTRY("qg128_native_finish", qg128_native_finish),
#endif
#ifdef QMQ_RTX_QG128_ACTION
    QMQ_ENTRY("qg128_cogact_resnorm", qg128_cogact_resnorm),
    QMQ_ENTRY("qg128_groot_epilogue", qg128_groot_epilogue),
#endif
#ifdef QMQ_RTX_QG128_GROOT_QKV
    QMQ_ENTRY("qg128_groot_qkv", qg128_groot_qkv),
#endif
#ifdef QMQ_RTX_QG128_BAND
    QMQ_ENTRY("qg128_swiglu_band", qg128_swiglu_band),
    QMQ_ENTRY("qg128_swiglu_packet", qg128_swiglu_packet),
#endif
#ifdef QMQ_RTX_QG128_CONSUMERS
    QMQ_ENTRY("qg128_port_produce", qg128_port_produce),
    QMQ_ENTRY("qg128_port_resnorm", qg128_port_resnorm),
#endif
#ifdef QMQ_RTX_QG128_SPLIT_NORM
    QMQ_ENTRY("qg128_port_split_resnorm", qg128_port_split_resnorm),
#endif
#ifdef QMQ_RTX_QG128_BF16_RESNORM
    QMQ_ENTRY("qg128_groot_bf16_resnorm", qg128_groot_bf16_resnorm),
#endif
#ifdef QMQ_RTX_QG128_RUNTIME
    QMQ_ENTRY("cudaGetLastError", cudaGetLastError),
#endif
    {nullptr, nullptr, 0, nullptr},
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_qmq_rtx_qg128", nullptr, -1, ops};

}  // namespace

PyMODINIT_FUNC PyInit__qmq_rtx_qg128() { return PyModule_Create(&module); }
