// Typed SM110a bindings for GR00T projection kernels and conditional graphs.
#include "python_call.hpp"

#include <cstdint>

struct __half;
struct __half2;
struct __nv_bfloat16;
struct __nv_bfloat162;
struct uint2;
struct uint4;
struct CUstream_st;
struct CUgraph_st;
struct CUgraphNode_st;
struct GraphState;
using Stream = CUstream_st*;
using Graph = CUgraph_st*;
using GraphNode = CUgraphNode_st*;

extern "C" {
int r1_qwen_patches(const uint8_t*, const uint16_t*, uint16_t*, Stream);
int groot_projection_ingress(const __half2*, __nv_bfloat162*, int, Stream);
int groot_projection_egress(const __nv_bfloat162*, const __half2*, __half2*, __half2*,
                            int, int, int, Stream);
int qg128_groot_epilogue(const __nv_bfloat16*, const __half*, __half*, int, int, bool, Stream);
int groot_prefix_fused_epilogue(const void*, const void*, void*, const void*, int, int, int,
                               const float*, int, void*, size_t, Stream);
int groot_prefix_quantize(const void*, void*, int, float*, float*, const float*, float*, Stream);
int groot_prefix_reuse_a8(const float*, const float*, float*, Stream);
int thor_qg128_nk_window(const unsigned*, const __nv_bfloat16*, const __nv_bfloat16*, const float*,
                         uint4*, int, int, int, int, int, int, int, Stream);
int thor_2sm_gemm(const void*, const void*, void*, int, int, int, float, const float*,
                  void*, size_t, int, Stream);
int thor_primary_residual_encode(const unsigned*, const unsigned*, const __nv_bfloat16*,
                                 const __nv_bfloat16*, const float*, int, int, uint8_t*,
                                 int8_t*, const int*, unsigned*, Stream);
int thor_bank_repack_corrections(unsigned*, const int*, int, Stream);
int thor_bank_fast_decode(const uint2*, const uint8_t*, const int*, const int8_t*,
                          const __nv_bfloat16*, const __nv_bfloat16*, const float*, const float*,
                          uint2*, int, int, int, int, int, Stream);
int thor_cross_cache_reset(int*, Stream);
int thor_cross_cache_split(Stream, int*, int, int, Graph*, GraphNode*, Graph*);
int thor_cross_cache_resume(Stream, Graph, GraphNode, Graph);
int groot_graph_create(GraphState**, Stream);
int groot_graph_start(GraphState*);
int groot_graph_stop(GraphState*);
int groot_graph_switch(GraphState*, const __nv_bfloat16*, int, const float*, const float*,
                       const float*, int, int*, const int*, Graph*);
int groot_branch_start(Stream, Graph);
int groot_branch_end(Stream);
int groot_graph_record(int*, int, int, Stream);
int groot_graph_finalize(GraphState*, size_t*);
int groot_graph_replay(GraphState*, Stream);
int groot_graph_delete(GraphState*);
const char* groot_cuda_error(int);
}

namespace {

bool check(int code, const char* operation) {
    if (!code) return true;
    PyErr_Format(PyExc_RuntimeError, "GR00T %s CUDA status %d: %s",
                 operation, code, groot_cuda_error(code));
    return false;
}

PyObject* create_graph(PyObject*, PyObject* stream_value) {
    const auto stream = qmq::unbox<Stream>(stream_value);
    if (PyErr_Occurred()) return nullptr;
    GraphState* handle = nullptr;
    if (!check(groot_graph_create(&handle, stream), "create graph")) return nullptr;
    return PyLong_FromVoidPtr(handle);
}

PyObject* finalize_graph(PyObject*, PyObject* graph_value) {
    const auto handle = qmq::unbox<GraphState*>(graph_value);
    if (PyErr_Occurred()) return nullptr;
    size_t nodes = 0;
    if (!check(groot_graph_finalize(handle, &nodes), "finalize graph")) return nullptr;
    return PyLong_FromSize_t(nodes);
}

PyObject* switch_graph(PyObject*, PyObject* args) {
    PyObject *graph, *input, *weights, *scales, *bias, *picked, *forced;
    int length, slot;
    if (!PyArg_ParseTuple(args, "OOiOOOiOO", &graph, &input, &length,
                          &weights, &scales, &bias, &slot, &picked, &forced)) return nullptr;
    const auto handle = qmq::unbox<GraphState*>(graph);
    const auto values = qmq::unbox<const __nv_bfloat16*>(input);
    const auto network = qmq::unbox<const float*>(weights);
    const auto temperatures = qmq::unbox<const float*>(scales);
    const auto offsets = qmq::unbox<const float*>(bias);
    const auto selected = qmq::unbox<int*>(picked);
    const auto forced_slots = qmq::unbox<const int*>(forced);
    if (PyErr_Occurred()) return nullptr;
    Graph branches[4]{};
    if (!check(groot_graph_switch(handle, values, length, network, temperatures, offsets,
                                  slot, selected, forced_slots, branches), "switch graph")) return nullptr;
    return Py_BuildValue("(KKKK)", reinterpret_cast<unsigned long long>(branches[0]),
                         reinterpret_cast<unsigned long long>(branches[1]),
                         reinterpret_cast<unsigned long long>(branches[2]),
                         reinterpret_cast<unsigned long long>(branches[3]));
}

PyObject* split_cross_cache(PyObject*, PyObject* args) {
    PyObject *stream_value, *state_value;
    int width, step;
    if (!PyArg_ParseTuple(args, "OOii", &stream_value, &state_value, &width, &step)) return nullptr;
    const auto stream = qmq::unbox<Stream>(stream_value);
    const auto state = qmq::unbox<int*>(state_value);
    if (PyErr_Occurred()) return nullptr;
    Graph parent{}, child{};
    GraphNode join{};
    if (!check(thor_cross_cache_split(stream, state, width, step, &parent, &join, &child),
               "split cross-attention cache")) return nullptr;
    return Py_BuildValue("(KKK)", reinterpret_cast<unsigned long long>(parent),
                         reinterpret_cast<unsigned long long>(join),
                         reinterpret_cast<unsigned long long>(child));
}

PyObject* error_string(PyObject*, PyObject* status_value) {
    const auto code = qmq::unbox<int>(status_value);
    if (PyErr_Occurred()) return nullptr;
    return PyUnicode_FromString(groot_cuda_error(code));
}

PyMethodDef ops[] = {
    {"create_graph", create_graph, METH_O, nullptr},
    {"finalize_graph", finalize_graph, METH_O, nullptr},
    {"switch_graph", switch_graph, METH_VARARGS, nullptr},
    {"split_cross_cache", split_cross_cache, METH_VARARGS, nullptr},
    {"error_string", error_string, METH_O, nullptr},
    QMQ_ENTRY("r1_qwen_patches", r1_qwen_patches),
    QMQ_ENTRY("groot_projection_ingress", groot_projection_ingress),
    QMQ_ENTRY("groot_projection_egress", groot_projection_egress),
    QMQ_ENTRY("qg128_groot_epilogue", qg128_groot_epilogue),
    QMQ_ENTRY("groot_prefix_fused_epilogue", groot_prefix_fused_epilogue),
    QMQ_ENTRY("groot_prefix_quantize", groot_prefix_quantize),
    QMQ_ENTRY("groot_prefix_reuse_a8", groot_prefix_reuse_a8),
    QMQ_ENTRY("thor_qg128_nk_window", thor_qg128_nk_window),
    QMQ_ENTRY("thor_2sm_gemm", thor_2sm_gemm),
    QMQ_ENTRY("thor_primary_residual_encode", thor_primary_residual_encode),
    QMQ_ENTRY("thor_bank_repack_corrections", thor_bank_repack_corrections),
    QMQ_ENTRY("thor_bank_fast_decode", thor_bank_fast_decode),
    QMQ_ENTRY("thor_cross_cache_reset", thor_cross_cache_reset),
    QMQ_ENTRY("thor_cross_cache_resume", thor_cross_cache_resume),
    QMQ_ENTRY("groot_graph_start", groot_graph_start),
    QMQ_ENTRY("groot_graph_stop", groot_graph_stop),
    QMQ_ENTRY("groot_branch_start", groot_branch_start),
    QMQ_ENTRY("groot_branch_end", groot_branch_end),
    QMQ_ENTRY("groot_graph_record", groot_graph_record),
    QMQ_ENTRY("groot_graph_replay", groot_graph_replay),
    QMQ_ENTRY("groot_graph_delete", groot_graph_delete),
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {PyModuleDef_HEAD_INIT, "_qmq_groot", nullptr, -1, ops};

}  // namespace

PyMODINIT_FUNC PyInit__qmq_groot() { return PyModule_Create(&module); }
