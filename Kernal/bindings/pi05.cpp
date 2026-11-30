// Typed SM110A bindings for the PI0.5 CUDA operators and conditional graph.
#include "python_call.hpp"
#include <cstdint>

struct __half;
struct __nv_bfloat16;
struct uint2;
struct uint4;
struct CUstream_st;
struct CUgraph_st;
struct CUgraphNode_st;
struct RoutedGraph;
using half = __half;
using cudaStream_t = CUstream_st*;
using cudaGraph_t = CUgraph_st*;
using cudaGraphNode_t = CUgraphNode_st*;

extern "C" {
int thor_2sm_gemm(const void* a,const void* b,void* d,int m,int n,int k,
                             float alpha,const float* alpha_device,void* ws,size_t bytes,
                             int variant,cudaStream_t stream);
int thor_2sm_vision_epilogue(const half* in,half* out,const half* bias,
                                        int m,int n,int op,cudaStream_t stream);
int thor_pack_e4m3(const unsigned* w, const __nv_bfloat16* s,
                              const __nv_bfloat16* c, const float* descale,
                              unsigned char* b, int k, int n, int bits, cudaStream_t stream);
int thor_gate_pack_tiled(const unsigned* w,const __nv_bfloat16* s,
                                     const __nv_bfloat16* c,const float* d,uint4* b,
                                     int k,int n,int bits,int cfg,cudaStream_t stream);
int skinny_a16_pack(const uint32_t* src,uint2* dst,int n,int k,cudaStream_t stream);
int thor_action_register(const __nv_bfloat16* x,const uint2* p,const __nv_bfloat16* s,
                                     const __nv_bfloat16* z,__nv_bfloat16* y,float* tmp,int* counters,
                                     int n,int k,int bits,int shape,int split,int fuse,int early,cudaStream_t stream);
int thor_action_register_fused(const void* x,const uint2* p,const __nv_bfloat16* s,
    const __nv_bfloat16* z,void* y,float* tmp,int* counters,int n,int k,int bits,int shape,int split,
    int input_fp8,float scale_a,cudaStream_t stream);
int thor_action_a8_to_bf16(const void* a,void* b,float scale,int size,cudaStream_t s);
int thor_action_bf16_to_half(const void* a,void* b,int size,cudaStream_t s);
int thor_2sm_compact_gate(const void* activation, const void* weights, void* compact,
                                      void* dummy, const float* down_scale, int tokens, int columns,
                                      int hidden, int k, float alpha, void* workspace, size_t size,
                                      cudaStream_t stream);
int thor_record_live_route(int* executed, int slot, int width, cudaStream_t stream);
int thor_bank_repack_corrections(unsigned* residual, const int* offsets, int groups, cudaStream_t stream);
int thor_bank_fast_decode(const uint2* primary, const uint8_t* residual, const int* offsets,
    const int8_t* minima, const __nv_bfloat16* scale, const __nv_bfloat16* center, const float* gain8,
    const float* gain, uint2* output, int begin, int count, int code_bits, int bits, int cap, cudaStream_t stream);
int thor_qg128_to_nvfp4(const unsigned* planes, const __nv_bfloat16* scales,
    const __nv_bfloat16* centers, const float* gain, uint2* packed, uint8_t* sfb,
    int n, int k, int bits, int start_row, int rows, cudaStream_t stream);
int thor_2sm_visual_tail(const void* a, const void* b, void* d, const void* bias,
                                    int m, int n, int k, float alpha, int op,
                                    void* workspace, size_t bytes, cudaStream_t stream);
int thor_2sm_visual_up_fp8(const void* a, const void* b, void* d, const void* bias,
                                     float alpha, void* workspace, size_t bytes, cudaStream_t stream);
int thor_primary_residual_encode(const unsigned* planes, const unsigned* primary,
    const __nv_bfloat16* scale, const __nv_bfloat16* center, const float* gain8,
    int groups, int code_bits, uint8_t* widths, int8_t* minima, const int* offsets,
    unsigned* residual, cudaStream_t stream);
int thor_primary_residual_decode(const unsigned* primary, const unsigned* residual,
    const int* offsets, const int8_t* minima, const __nv_bfloat16* scale,
    const __nv_bfloat16* center, const float* gain8, const float* gain, unsigned* output,
    int begin, int count, int code_bits, int bits, int max_ctas, cudaStream_t stream);
int thor_qg128_nk_window(const unsigned* p,const __nv_bfloat16* s,const __nv_bfloat16* z,
                                    const float* g,uint4* y,int k,int n,int offset,int width,
                                    int bits,int choice,int cap,cudaStream_t stream);
int thor_2sm_window(const void* a,const void* b,void* d,int m,int n,int k,int ld,
                             float alpha,const float* alpha_device,void* ws,size_t bytes,
                             int variant,cudaStream_t stream);
int pi_prefix_join(cudaStream_t s,cudaGraph_t parent,cudaGraphNode_t join,cudaGraph_t child);
int pi_prefix_miss(cudaStream_t s,int* tag,int bits,cudaGraph_t* parent,cudaGraphNode_t* join,cudaGraph_t* child);
int ir_new(RoutedGraph** out, cudaStream_t stream);
int ir_start(RoutedGraph* state);
int ir_stop(RoutedGraph* state);
int ir_activation_mlp_switch(RoutedGraph* state, const __half* ptr, int length,
                                        const float* network, const float* scales, const float* bias,
                                        int slot, int* desired, float* features, int* forced,
                                        cudaGraph_t* bodies);
int ir_branch_start(cudaStream_t stream, cudaGraph_t body);
int ir_branch_stop(cudaStream_t stream);
int ir_instantiate(RoutedGraph* state, size_t* nodes);
int ir_replay(RoutedGraph* state);
int ir_delete(RoutedGraph* state);
const char* ir_error(int value);
}

namespace {

bool check(int code, const char* operation) {
    if (!code) return true;
    PyErr_Format(PyExc_RuntimeError, "%s failed with CUDA status %d: %s", operation, code, ir_error(code));
    return false;
}

PyObject* create_graph(PyObject*, PyObject* stream_object) {
    auto stream = qmq::unbox<cudaStream_t>(stream_object);
    if (PyErr_Occurred()) return nullptr;
    RoutedGraph* handle = nullptr;
    if (!check(ir_new(&handle, stream), "Create QMQ graph")) return nullptr;
    return PyLong_FromVoidPtr(handle);
}

PyObject* instantiate_graph(PyObject*, PyObject* graph_object) {
    auto handle = qmq::unbox<RoutedGraph*>(graph_object);
    if (PyErr_Occurred()) return nullptr;
    std::size_t nodes = 0;
    if (!check(ir_instantiate(handle, &nodes), "Instantiate QMQ graph")) return nullptr;
    return PyLong_FromSize_t(nodes);
}

PyObject* activation_switch(PyObject*, PyObject* args) {
    PyObject *graph, *input, *network, *scales, *bias, *picked, *forced;
    int length, slot;
    if (!PyArg_ParseTuple(args, "OOiOOOiOO", &graph, &input, &length, &network, &scales, &bias,
                          &slot, &picked, &forced)) return nullptr;
    auto handle = qmq::unbox<RoutedGraph*>(graph);
    auto values = qmq::unbox<const __half*>(input);
    auto weights = qmq::unbox<const float*>(network);
    auto temperatures = qmq::unbox<const float*>(scales);
    auto offset = qmq::unbox<const float*>(bias);
    auto selected = qmq::unbox<int*>(picked);
    auto force = qmq::unbox<int*>(forced);
    if (PyErr_Occurred()) return nullptr;
    cudaGraph_t branches[4]{};
    if (!check(ir_activation_mlp_switch(handle, values, length, weights, temperatures, offset, slot,
                                        selected, nullptr, force, branches), "Capture QMQ precision branches"))
        return nullptr;
    return Py_BuildValue("(KKKK)", reinterpret_cast<unsigned long long>(branches[0]),
                         reinterpret_cast<unsigned long long>(branches[1]), reinterpret_cast<unsigned long long>(branches[2]),
                         reinterpret_cast<unsigned long long>(branches[3]));
}

PyObject* prefix_miss(PyObject*, PyObject* args) {
    PyObject *stream, *tag;
    int bits;
    if (!PyArg_ParseTuple(args, "OOi", &stream, &tag, &bits)) return nullptr;
    auto s = qmq::unbox<cudaStream_t>(stream);
    auto t = qmq::unbox<int*>(tag);
    if (PyErr_Occurred()) return nullptr;
    cudaGraph_t parent{}, child{};
    cudaGraphNode_t join{};
    if (!check(pi_prefix_miss(s, t, bits, &parent, &join, &child), "Capture prefix cache miss")) return nullptr;
    return Py_BuildValue("(KKK)", reinterpret_cast<unsigned long long>(parent),
                         reinterpret_cast<unsigned long long>(join), reinterpret_cast<unsigned long long>(child));
}

PyObject* cuda_error(PyObject*, PyObject* status) {
    const auto code = qmq::unbox<int>(status);
    if (PyErr_Occurred()) return nullptr;
    return PyUnicode_FromString(ir_error(code));
}

PyMethodDef ops[] = {
    {"create_graph", create_graph, METH_O, nullptr},
    {"instantiate_graph", instantiate_graph, METH_O, nullptr},
    {"activation_switch", activation_switch, METH_VARARGS, nullptr},
    {"prefix_miss", prefix_miss, METH_VARARGS, nullptr},
    {"cuda_error", cuda_error, METH_O, nullptr},
    QMQ_ENTRY("thor_2sm_gemm", thor_2sm_gemm),
    QMQ_ENTRY("thor_2sm_vision_epilogue", thor_2sm_vision_epilogue),
    QMQ_ENTRY("thor_pack_e4m3", thor_pack_e4m3),
    QMQ_ENTRY("thor_gate_pack_tiled", thor_gate_pack_tiled),
    QMQ_ENTRY("skinny_a16_pack", skinny_a16_pack),
    QMQ_ENTRY("thor_action_register", thor_action_register),
    QMQ_ENTRY("thor_action_register_fused", thor_action_register_fused),
    QMQ_ENTRY("thor_action_a8_to_bf16", thor_action_a8_to_bf16),
    QMQ_ENTRY("thor_action_bf16_to_half", thor_action_bf16_to_half),
    QMQ_ENTRY("thor_2sm_compact_gate", thor_2sm_compact_gate),
    QMQ_ENTRY("thor_record_live_route", thor_record_live_route),
    QMQ_ENTRY("thor_bank_repack_corrections", thor_bank_repack_corrections),
    QMQ_ENTRY("thor_bank_fast_decode", thor_bank_fast_decode),
    QMQ_ENTRY("thor_qg128_to_nvfp4", thor_qg128_to_nvfp4),
    QMQ_ENTRY("thor_2sm_visual_tail", thor_2sm_visual_tail),
    QMQ_ENTRY("thor_2sm_visual_up_fp8", thor_2sm_visual_up_fp8),
    QMQ_ENTRY("thor_primary_residual_encode", thor_primary_residual_encode),
    QMQ_ENTRY("thor_primary_residual_decode", thor_primary_residual_decode),
    QMQ_ENTRY("thor_qg128_nk_window", thor_qg128_nk_window),
    QMQ_ENTRY("thor_2sm_window", thor_2sm_window),
    QMQ_ENTRY("pi_prefix_join", pi_prefix_join),
    QMQ_ENTRY("ir_start", ir_start),
    QMQ_ENTRY("ir_stop", ir_stop),
    QMQ_ENTRY("ir_branch_start", ir_branch_start),
    QMQ_ENTRY("ir_branch_stop", ir_branch_stop),
    QMQ_ENTRY("ir_replay", ir_replay),
    QMQ_ENTRY("ir_delete", ir_delete),
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {PyModuleDef_HEAD_INIT, "_qmq_pi05", nullptr, -1, ops};

}  // namespace

PyMODINIT_FUNC PyInit__qmq_pi05() { return PyModule_Create(&module); }
