// The RTX π0.5 router exposes a distinct launcher ABI from the QG128 port.
#include "python_call.hpp"

struct RoutedGraph;
struct CUstream_st;
struct CUgraph_st;
using Stream = CUstream_st*;
using Graph = CUgraph_st*;

extern "C" {
const char* ir_error(int);
int ir_new(RoutedGraph**, Stream);
int ir_start(RoutedGraph*);
int ir_stop(RoutedGraph*);
int ir_probe(const void*, int, float*, int, Stream);
int ir_record(int*, int, int, Stream);
int ir_branch_start(Stream, Graph);
int ir_branch_stop(Stream);
int ir_switch(RoutedGraph*, const void*, int, float*, int, const float*, int*, int*, Graph*);
int ir_activation_mlp_switch(RoutedGraph*, const void*, int, const float*, const float*, const float*,
                             int, int*, float*, int*, Graph*);
int ir_instantiate(RoutedGraph*, std::size_t*);
int ir_replay(RoutedGraph*);
}

namespace {
bool check(int status, const char* operation) {
    if (!status) return true;
    PyErr_Format(PyExc_RuntimeError, "%s failed with CUDA status %d: %s", operation, status, ir_error(status));
    return false;
}

PyObject* create(PyObject*, PyObject* arg) {
    const auto stream = qmq::unbox<Stream>(arg);
    if (PyErr_Occurred()) return nullptr;
    RoutedGraph* graph{};
    if (!check(ir_new(&graph, stream), "Create conditional graph")) return nullptr;
    return PyLong_FromVoidPtr(graph);
}

PyObject* instantiate(PyObject*, PyObject* arg) {
    auto* graph = qmq::unbox<RoutedGraph*>(arg);
    if (PyErr_Occurred()) return nullptr;
    std::size_t nodes{};
    if (!check(ir_instantiate(graph, &nodes), "Instantiate conditional graph")) return nullptr;
    return PyLong_FromSize_t(nodes);
}

PyObject* children_tuple(Graph* children) {
    return Py_BuildValue("(KKKK)", reinterpret_cast<unsigned long long>(children[0]),
                         reinterpret_cast<unsigned long long>(children[1]),
                         reinterpret_cast<unsigned long long>(children[2]),
                         reinterpret_cast<unsigned long long>(children[3]));
}

PyObject* split(PyObject*, PyObject* args) {
    PyObject *root, *input, *scores, *thresholds, *picked, *forced;
    int length, slot;
    if (!PyArg_ParseTuple(args, "OOiOiOOO", &root, &input, &length, &scores, &slot,
                         &thresholds, &picked, &forced)) return nullptr;
    const auto native = std::make_tuple(qmq::unbox<RoutedGraph*>(root), qmq::unbox<const void*>(input), length,
                     qmq::unbox<float*>(scores), slot, qmq::unbox<const float*>(thresholds),
                     qmq::unbox<int*>(picked), qmq::unbox<int*>(forced));
    if (PyErr_Occurred()) return nullptr;
    Graph children[4]{};
    if (!check(std::apply(ir_switch, std::tuple_cat(native, std::make_tuple(children))),
               "Create precision branches")) return nullptr;
    return children_tuple(children);
}

PyObject* split_activation(PyObject*, PyObject* args) {
    PyObject *root, *input, *weights, *scales, *bias, *picked, *features, *forced;
    int length, slot;
    if (!PyArg_ParseTuple(args, "OOiOOOiOOO", &root, &input, &length, &weights, &scales, &bias, &slot,
                         &picked, &features, &forced)) return nullptr;
    const auto native = std::make_tuple(qmq::unbox<RoutedGraph*>(root), qmq::unbox<const void*>(input), length,
                     qmq::unbox<const float*>(weights), qmq::unbox<const float*>(scales),
                     qmq::unbox<const float*>(bias), slot, qmq::unbox<int*>(picked),
                     qmq::unbox<float*>(features), qmq::unbox<int*>(forced));
    if (PyErr_Occurred()) return nullptr;
    Graph children[4]{};
    if (!check(std::apply(ir_activation_mlp_switch, std::tuple_cat(native, std::make_tuple(children))),
               "Create activation-driven branches")) return nullptr;
    return children_tuple(children);
}

PyObject* cuda_error(PyObject*, PyObject* arg) {
    const auto code = qmq::unbox<int>(arg);
    if (PyErr_Occurred()) return nullptr;
    return PyUnicode_FromString(ir_error(code));
}

PyMethodDef methods[] = {
    {"create", create, METH_O, nullptr},
    {"instantiate", instantiate, METH_O, nullptr},
    {"split", split, METH_VARARGS, nullptr},
    {"split_activation", split_activation, METH_VARARGS, nullptr},
    {"cuda_error", cuda_error, METH_O, nullptr},
    QMQ_ENTRY("ir_start", ir_start),
    QMQ_ENTRY("ir_stop", ir_stop),
    QMQ_ENTRY("ir_branch_start", ir_branch_start),
    QMQ_ENTRY("ir_branch_stop", ir_branch_stop),
    QMQ_ENTRY("ir_probe", ir_probe),
    QMQ_ENTRY("ir_record", ir_record),
    QMQ_ENTRY("ir_replay", ir_replay),
    {nullptr, nullptr, 0, nullptr}
};

PyModuleDef module = {PyModuleDef_HEAD_INIT, "_qmq_rtx_pi05_router", nullptr, -1, methods};
}  // namespace

PyMODINIT_FUNC PyInit__qmq_rtx_pi05_router() { return PyModule_Create(&module); }
