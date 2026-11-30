// Bind the QMQ conditional graph compiled for CogACT.
#include "python_call.hpp"

struct RoutedGraph;
struct __nv_bfloat16;
struct CUstream_st;
struct CUgraph_st;
struct CUgraphExec_st;
using cudaStream_t = CUstream_st*;
using cudaGraph_t = CUgraph_st*;
using cudaGraphExec_t = CUgraphExec_st*;

extern "C" {
const char* ir_error(int value);
int ir_new(RoutedGraph** out, cudaStream_t stream);
int ir_start(RoutedGraph* state);
int ir_stop(RoutedGraph* state);
int ir_branch_start(cudaStream_t stream, cudaGraph_t body);
int ir_branch_stop(cudaStream_t stream);
int ir_record(int* actual, int slot, int bits, cudaStream_t stream);
int ir_instantiate(RoutedGraph* state, size_t* nodes);
int ir_activation_mlp_switch(RoutedGraph* state, const __nv_bfloat16* ptr, int length,
                                        const float* network, const float* scales, const float* bias,
                                        int slot, int* desired, float* features, int* forced,
                                        cudaGraph_t* bodies);
int ir_replay_children(RoutedGraph* state,cudaStream_t stream);
int ir_default_or_alternate(RoutedGraph* state, const __nv_bfloat16* values, int length,
                                       const float* network, const float* scales, const float* bias,
                                       int slot, int* desired, float* features, const int* forced,
                                       int preferred, cudaGraph_t* bodies);
int ir_device_tail(RoutedGraph* state, const __nv_bfloat16* values, int length,
                             const float* network, const float* scales, const float* bias,
                             int slot, int* desired, float* features, const int* forced,
                             const cudaGraphExec_t* ordering, int* launch_status);
int ir_device_upload(RoutedGraph* state,cudaGraphExec_t* exec,size_t* nodes);
int ir_device_append(RoutedGraph* branch,const RoutedGraph* continuation);
int ir_score_depth(const __nv_bfloat16* values,int length,const float* network,
                              const float* scales,const float* bias,int slot,int* desired,
                              float* diagnostics,const int* forced,cudaStream_t stream);
int ir_stamp_prefix(unsigned long long* clock,cudaStream_t stream);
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
    RoutedGraph* handle{};
    if (!check(ir_new(&handle, stream), "Create QMQ graph")) return nullptr;
    return PyLong_FromVoidPtr(handle);
}

PyObject* instantiate_graph(PyObject*, PyObject* graph_object) {
    auto graph = qmq::unbox<RoutedGraph*>(graph_object);
    if (PyErr_Occurred()) return nullptr;
    std::size_t nodes{};
    if (!check(ir_instantiate(graph, &nodes), "Instantiate QMQ graph")) return nullptr;
    return PyLong_FromSize_t(nodes);
}

#ifdef QMQ_ROUTER_DEVICE_TAIL
PyObject* upload_graph(PyObject*, PyObject* graph_object) {
    auto graph = qmq::unbox<RoutedGraph*>(graph_object);
    if (PyErr_Occurred()) return nullptr;
    cudaGraphExec_t executable{};
    std::size_t nodes{};
    if (!check(ir_device_upload(graph, &executable, &nodes), "Upload QMQ device graph")) return nullptr;
    return Py_BuildValue("(KK)", reinterpret_cast<unsigned long long>(executable),
                         static_cast<unsigned long long>(nodes));
}
#endif

template<bool Prefer>
PyObject* activation_branches(PyObject*, PyObject* args) {
    PyObject *graph, *input, *network, *scales, *bias, *picked, *features, *forced;
    int length, slot, preferred;
    if constexpr (Prefer) {
        if (!PyArg_ParseTuple(args, "OOiOOOiOOOi", &graph, &input, &length, &network, &scales,
                              &bias, &slot, &picked, &features, &forced, &preferred)) return nullptr;
    } else {
        if (!PyArg_ParseTuple(args, "OOiOOOiOOO", &graph, &input, &length, &network, &scales,
                              &bias, &slot, &picked, &features, &forced)) return nullptr;
    }
    auto inputs = std::make_tuple(
        qmq::unbox<RoutedGraph*>(graph), qmq::unbox<const __nv_bfloat16*>(input), length,
        qmq::unbox<const float*>(network), qmq::unbox<const float*>(scales), qmq::unbox<const float*>(bias),
        slot, qmq::unbox<int*>(picked), qmq::unbox<float*>(features), qmq::unbox<int*>(forced));
    if (PyErr_Occurred()) return nullptr;
    cudaGraph_t children[4]{};
    int result;
    if constexpr (Prefer) {
        result = std::apply(ir_default_or_alternate, std::tuple_cat(inputs, std::make_tuple(preferred, children)));
    } else {
        result = std::apply(ir_activation_mlp_switch, std::tuple_cat(inputs, std::make_tuple(children)));
    }
    if (!check(result, "Create QMQ activation branches")) return nullptr;
    return Py_BuildValue("(KKKK)", reinterpret_cast<unsigned long long>(children[0]),
                         reinterpret_cast<unsigned long long>(children[1]),
                         reinterpret_cast<unsigned long long>(children[2]),
                         reinterpret_cast<unsigned long long>(children[3]));
}

PyObject* cuda_error(PyObject*, PyObject* status) {
    const auto value = qmq::unbox<int>(status);
    if (PyErr_Occurred()) return nullptr;
    return PyUnicode_FromString(ir_error(value));
}

PyMethodDef ops[] = {
    {"create", create_graph, METH_O, nullptr},
    {"instantiate", instantiate_graph, METH_O, nullptr},
    {"split", activation_branches<false>, METH_VARARGS, nullptr},
#ifdef QMQ_ROUTER_PREFERRED
    {"split_preferred", activation_branches<true>, METH_VARARGS, nullptr},
#endif
    {"cuda_error", cuda_error, METH_O, nullptr},
    QMQ_ENTRY("ir_start", ir_start),
    QMQ_ENTRY("ir_stop", ir_stop),
    QMQ_ENTRY("ir_branch_start", ir_branch_start),
    QMQ_ENTRY("ir_branch_stop", ir_branch_stop),
    QMQ_ENTRY("ir_record", ir_record),
    QMQ_ENTRY("ir_replay_children", ir_replay_children),
#ifdef QMQ_ROUTER_DEVICE_TAIL
    {"upload", upload_graph, METH_O, nullptr},
    QMQ_ENTRY("ir_device_tail", ir_device_tail),
    QMQ_ENTRY("ir_device_append", ir_device_append),
#endif
#ifdef QMQ_ROUTER_DEPTH
    QMQ_ENTRY("ir_score_depth", ir_score_depth),
#endif
#ifdef QMQ_ROUTER_TIMER
    QMQ_ENTRY("ir_stamp_prefix", ir_stamp_prefix),
#endif
    {nullptr, nullptr, 0, nullptr}
};

PyModuleDef module = {PyModuleDef_HEAD_INIT, "_qmq_router", nullptr, -1, ops};

}  // namespace

PyMODINIT_FUNC PyInit__qmq_router() { return PyModule_Create(&module); }
