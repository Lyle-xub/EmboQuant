// Typed six-way CogACT-LIBERO action branch and execution receipt.
#include "python_call.hpp"

struct RoutedGraph;
struct __nv_bfloat16;
struct CUgraph_st;
struct CUstream_st;
using Graph = CUgraph_st*;
using Stream = CUstream_st*;

extern "C" {
const char* ir_error(int);
int ir_hybrid_action(RoutedGraph*, const __nv_bfloat16*, int, const float*, const float*,
                     const float*, int, int, int*, float*, const int*, const int*,
                     const int*, const int*, Graph*);
int ir_hybrid_receipt(const int*, int*, int*, int*, int, int, int, int, Stream);
}

namespace {

PyObject* split(PyObject*, PyObject* args) {
    PyObject *graph, *input, *network, *scale, *bias, *desired, *features;
    PyObject *forced, *enabled, *incoming, *fresh;
    int length, slot, step;
    if (!PyArg_ParseTuple(args, "OOiOOOiiOOOOOO", &graph, &input, &length, &network,
                          &scale, &bias, &slot, &step, &desired, &features, &forced,
                          &enabled, &incoming, &fresh)) return nullptr;
    auto values = std::make_tuple(
        qmq::unbox<RoutedGraph*>(graph), qmq::unbox<const __nv_bfloat16*>(input), length,
        qmq::unbox<const float*>(network), qmq::unbox<const float*>(scale),
        qmq::unbox<const float*>(bias), slot, step, qmq::unbox<int*>(desired),
        qmq::unbox<float*>(features), qmq::unbox<const int*>(forced), qmq::unbox<const int*>(enabled),
        qmq::unbox<const int*>(incoming), qmq::unbox<const int*>(fresh));
    if (PyErr_Occurred()) return nullptr;
    Graph children[6]{};
    int status = std::apply(ir_hybrid_action, std::tuple_cat(values, std::make_tuple(children)));
    if (status) {
        PyErr_Format(PyExc_RuntimeError, "Create QMQ hybrid action branches: CUDA error %d: %s",
                     status, ir_error(status));
        return nullptr;
    }
    PyObject* result = PyTuple_New(6);
    if (!result) return nullptr;
    for (int index = 0; index < 6; ++index) {
        PyObject* child = PyLong_FromVoidPtr(children[index]);
        if (!child) {
            Py_DECREF(result);
            return nullptr;
        }
        PyTuple_SET_ITEM(result, index, child);
    }
    return result;
}

PyMethodDef ops[] = {
    {"split", split, METH_VARARGS, nullptr},
    QMQ_ENTRY("ir_hybrid_receipt", ir_hybrid_receipt),
    {nullptr, nullptr, 0, nullptr},
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_qmq_rtx_hybrid_graph", nullptr, -1, ops};

}  // namespace

PyMODINIT_FUNC PyInit__qmq_rtx_hybrid_graph() { return PyModule_Create(&module); }
