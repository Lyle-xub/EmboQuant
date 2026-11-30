// Typed FP16 residual controls for the existing Thor replay streams.
#include "python_call.hpp"

struct __half2;
struct CUstream_st;
struct CUgraph_st;
struct CUgraphNode_st;
using Stream = CUstream_st*;
using Graph = CUgraph_st*;
using GraphNode = CUgraphNode_st*;

extern "C" {
int qmq_residual_begin(int*, int, int, bool, bool, Stream);
int qmq_residual_split(Stream, int*, int, int, int, int, bool, Graph*, GraphNode*, Graph*);
int qmq_residual_snapshot(Stream, const void*, void*, int);
int qmq_residual_finish(Stream, Graph, GraphNode, Graph, const int*, __half2*, const __half2*,
                        __half2*, const __half2*, const __half2*, int);
}

namespace {

PyObject* split(PyObject*, PyObject* args) {
    PyObject *stream_value, *state_value;
    int step, width, steps, cross_steps, adjacent;
    if (!PyArg_ParseTuple(args, "OOiiiip", &stream_value, &state_value, &step, &width,
                          &steps, &cross_steps, &adjacent)) return nullptr;
    const auto stream = qmq::unbox<Stream>(stream_value);
    const auto state = qmq::unbox<int*>(state_value);
    if (PyErr_Occurred()) return nullptr;
    Graph parent{}, child{};
    GraphNode join{};
    const int code = qmq_residual_split(stream, state, step, width, steps, cross_steps,
                                        adjacent != 0, &parent, &join, &child);
    if (code) {
        PyErr_Format(PyExc_RuntimeError, "Capture residual branch failed with CUDA status %d", code);
        return nullptr;
    }
    return Py_BuildValue("(KKK)", reinterpret_cast<unsigned long long>(parent),
                         reinterpret_cast<unsigned long long>(join),
                         reinterpret_cast<unsigned long long>(child));
}

PyMethodDef ops[] = {
    {"split", split, METH_VARARGS, nullptr},
    QMQ_ENTRY("begin", qmq_residual_begin),
    QMQ_ENTRY("snapshot", qmq_residual_snapshot),
    QMQ_ENTRY("finish", qmq_residual_finish),
    {nullptr, nullptr, 0, nullptr},
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_qmq_thor_residual", nullptr, -1, ops};

}  // namespace

PyMODINIT_FUNC PyInit__qmq_thor_residual() { return PyModule_Create(&module); }
