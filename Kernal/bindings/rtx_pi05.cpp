// Native launch interfaces for the pinned RTX 5090 π0.5 runtime.
#include "python_call.hpp"
#include <cstdint>

struct CUstream_st;
struct CUgraph_st;
struct CUgraphExec_st;
struct CUevent_st;
using Stream = CUstream_st*;
using Graph = CUgraph_st*;
using GraphExec = CUgraphExec_st*;
using Event = CUevent_st*;

extern "C" {
int pi05_split_kv(const void*, const void*, const void*, void*, int, int, const int*, float*, Stream);
std::size_t pi05_split_kv_workspace(int);
int pi05_w4_norm_pack(const void*, const void*, const void*, void*, void*, void*, float*, int, int, float, Stream);
int pi05_w4_geglu_pack(const float*, const float*, const float*, void*, void*, float*, int, int, int, Stream);
int pi05_w4_reduce(const float*, const float*, const float*, void*, const void*, int, int, int, Stream);
int ae_tiered_pack(const void*, void*, void*, float*, int, int, int, int, Stream);
int pi05_event_new(Event*);
int pi05_event_mark(Event, Stream);
int pi05_event_ms(float*, Event, Event);
int pi05_chain_rope(const float*, const float*, const float*, const void*, void*, void*, void*, const void*, int, int, Stream);
int pi05_chain_geglu(const float*, const float*, const float*, const float*, void*, void*, int, Stream);
int pi05_fp8_geglu(const float*, const float*, const float*, const float*, void*, void*, int, Stream);
int pi05_chain_residual(const float*, const float*, const float*, void*, const void*, int, int, Stream);
int pi05_chain_peak(const void*, float*, int, Stream);
int pi05_qg128_transcode(const void*, const void*, const void*, const float*, void*, void*, int, int, int, int, int, int, Stream);
int pi05_qg128_gate_band_transcode(const void*, const void*, const void*, const float*, void*, int, int, int, int, int, Stream);
int pi05_prefix_geglu_pack(const void*, void*, void*, const float*, int, int, int, Stream);
int pi05_gate_band_geglu_a8(const void*, void*, const float*, int, int, int, int, Stream);
int pi05_w4_residual_norm(const void*, const float*, const float*, void*, const void*, const void*, const void*, void*, void*, float*, int, float, Stream);
int pi05_fp8_residual_norm(const void*, const float*, const float*, void*, const void*, const void*, const void*, void*, void*, float*, int, float, Stream);
int flashrt_stack_delta(const void*, const void*, void*, int, Stream);
int flashrt_slice_bf16_variant(const void*, const void*, const void*, const void*, const void*, void*, int, int, int, int, int, Stream, int);
int qmq_pai_bf16_gate_norm(const void*, const void*, const void*, const void*, const void*, void*, void*, int, float, Stream);
int cudaMemcpyAsync(void*, const void*, std::size_t, int, Stream);
int cudaMemcpy2DAsync(void*, std::size_t, const void*, std::size_t, std::size_t, std::size_t, int, Stream);
int cudaStreamBeginCapture(Stream, int);
int cudaStreamEndCapture(Stream, Graph*);
int cudaGraphInstantiateWithFlags(GraphExec*, Graph, unsigned long long);
int cudaGraphGetNodes(Graph, void**, std::size_t*);
int cudaGraphLaunch(GraphExec, Stream);
int cudaGraphDestroy(Graph);
int cudaGraphExecDestroy(GraphExec);
}

namespace {
[[maybe_unused]] bool check(int status, const char* operation) {
    if (status == 0) return true;
    PyErr_Format(PyExc_RuntimeError, "%s failed with CUDA status %d", operation, status);
    return false;
}

#ifdef QMQ_RTX_PI05_EVENTS
PyObject* new_event(PyObject*, PyObject*) {
    Event event{};
    if (!check(pi05_event_new(&event), "Create timing event")) return nullptr;
    return PyLong_FromVoidPtr(event);
}

PyObject* event_ms(PyObject*, PyObject* args) {
    PyObject *first, *last;
    if (!PyArg_UnpackTuple(args, "elapsed", 2, 2, &first, &last)) return nullptr;
    const auto start = qmq::unbox<Event>(first);
    const auto end = qmq::unbox<Event>(last);
    if (PyErr_Occurred()) return nullptr;
    float elapsed{};
    if (!check(pi05_event_ms(&elapsed, start, end), "Read timing event")) return nullptr;
    return PyFloat_FromDouble(elapsed);
}
#endif

#ifdef QMQ_RTX_PI05_CUDART
PyObject* finish_capture(PyObject*, PyObject* arg) {
    const auto stream = qmq::unbox<Stream>(arg);
    if (PyErr_Occurred()) return nullptr;
    Graph graph{};
    GraphExec executable{};
    std::size_t nodes{};
    if (!check(cudaStreamEndCapture(stream, &graph), "End CUDA Graph capture")) return nullptr;
    if (!check(cudaGraphGetNodes(graph, nullptr, &nodes), "Count CUDA Graph nodes") ||
        !check(cudaGraphInstantiateWithFlags(&executable, graph, 0), "Instantiate CUDA Graph")) {
        cudaGraphDestroy(graph);
        return nullptr;
    }
    cudaGraphDestroy(graph);
    return Py_BuildValue("(KK)", reinterpret_cast<unsigned long long>(executable),
                         static_cast<unsigned long long>(nodes));
}
#endif

PyMethodDef methods[] = {
#ifdef QMQ_RTX_PI05_SPLIT
    QMQ_ENTRY("pi05_split_kv", pi05_split_kv),
    QMQ_ENTRY("pi05_split_kv_workspace", pi05_split_kv_workspace),
#endif
#ifdef QMQ_RTX_PI05_BRIDGE
    QMQ_ENTRY("pi05_w4_norm_pack", pi05_w4_norm_pack),
    QMQ_ENTRY("pi05_w4_geglu_pack", pi05_w4_geglu_pack),
    QMQ_ENTRY("pi05_w4_reduce", pi05_w4_reduce),
#endif
#ifdef QMQ_RTX_PI05_PACK
    QMQ_ENTRY("ae_tiered_pack", ae_tiered_pack),
#endif
#ifdef QMQ_RTX_PI05_EVENTS
    {"create_event", new_event, METH_NOARGS, nullptr},
    QMQ_ENTRY("pi05_event_mark", pi05_event_mark),
    {"elapsed", event_ms, METH_VARARGS, nullptr},
#endif
#ifdef QMQ_RTX_PI05_CHAIN
    QMQ_ENTRY("pi05_chain_rope", pi05_chain_rope),
    QMQ_ENTRY("pi05_chain_geglu", pi05_chain_geglu),
    QMQ_ENTRY("pi05_fp8_geglu", pi05_fp8_geglu),
    QMQ_ENTRY("pi05_chain_residual", pi05_chain_residual),
    QMQ_ENTRY("pi05_chain_peak", pi05_chain_peak),
#endif
#ifdef QMQ_RTX_PI05_TRANSCODE
    QMQ_ENTRY("pi05_qg128_transcode", pi05_qg128_transcode),
    QMQ_ENTRY("pi05_qg128_gate_band_transcode", pi05_qg128_gate_band_transcode),
#endif
#ifdef QMQ_RTX_PI05_PREFIX
    QMQ_ENTRY("pi05_prefix_geglu_pack", pi05_prefix_geglu_pack),
#endif
#ifdef QMQ_RTX_PI05_BAND
    QMQ_ENTRY("pi05_gate_band_geglu_a8", pi05_gate_band_geglu_a8),
#endif
#ifdef QMQ_RTX_PI05_RESNORM
    QMQ_ENTRY("pi05_w4_residual_norm", pi05_w4_residual_norm),
#endif
#ifdef QMQ_RTX_PI05_RESNORM_FP8
    QMQ_ENTRY("pi05_fp8_residual_norm", pi05_fp8_residual_norm),
#endif
#ifdef QMQ_RTX_PI05_RESIDUAL
    QMQ_ENTRY("flashrt_stack_delta", flashrt_stack_delta),
#endif
#ifdef QMQ_RTX_PI05_DIRECT
    QMQ_ENTRY("flashrt_slice_bf16_variant", flashrt_slice_bf16_variant),
#endif
#ifdef QMQ_RTX_PI05_PAI
    QMQ_ENTRY("qmq_pai_bf16_gate_norm", qmq_pai_bf16_gate_norm),
#endif
#ifdef QMQ_RTX_PI05_CUDART
    QMQ_ENTRY("copy", cudaMemcpyAsync),
    QMQ_ENTRY("copy_rows", cudaMemcpy2DAsync),
    QMQ_ENTRY("begin_capture", cudaStreamBeginCapture),
    {"finish_capture", finish_capture, METH_O, nullptr},
    QMQ_ENTRY("launch", cudaGraphLaunch),
    QMQ_ENTRY("destroy", cudaGraphExecDestroy),
#endif
    {nullptr, nullptr, 0, nullptr}
};

PyModuleDef module = {PyModuleDef_HEAD_INIT, "_qmq_rtx_pi05", nullptr, -1, methods};
}  // namespace

PyMODINIT_FUNC PyInit__qmq_rtx_pi05() { return PyModule_Create(&module); }
