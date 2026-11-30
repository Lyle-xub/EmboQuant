// Typed six-way residual SWITCH for the current CogACT Thor action stage.
#include "python_call.hpp"

struct RoutedGraph;
struct __nv_bfloat16;
struct CUgraph_st;
using Graph = CUgraph_st*;

extern "C" int cogact_residual_switch(RoutedGraph*, const __nv_bfloat16*, int, const float*,
                                      const float*, const float*, int, int*, float*, const int*,
                                      const int*, int*, int*, int*, bool, Graph*);

namespace {

PyObject* split(PyObject*, PyObject* args) {
    PyObject *graph, *input, *network, *scale, *bias, *desired, *features;
    PyObject *forced, *cross, *tags, *kinds, *sources;
    int length, slot, adjacent;
    if (!PyArg_ParseTuple(args, "OOiOOOiOOOOOOOp", &graph, &input, &length, &network, &scale,
                          &bias, &slot, &desired, &features, &forced, &cross, &tags, &kinds,
                          &sources, &adjacent)) return nullptr;
    auto values = std::make_tuple(
        qmq::unbox<RoutedGraph*>(graph), qmq::unbox<const __nv_bfloat16*>(input), length,
        qmq::unbox<const float*>(network), qmq::unbox<const float*>(scale),
        qmq::unbox<const float*>(bias), slot, qmq::unbox<int*>(desired), qmq::unbox<float*>(features),
        qmq::unbox<const int*>(forced), qmq::unbox<const int*>(cross), qmq::unbox<int*>(tags),
        qmq::unbox<int*>(kinds), qmq::unbox<int*>(sources), adjacent != 0);
    if (PyErr_Occurred()) return nullptr;
    Graph children[6]{};
    const int code = std::apply(cogact_residual_switch, std::tuple_cat(values, std::make_tuple(children)));
    if (code) {
        PyErr_Format(PyExc_RuntimeError, "Capture CogACT residual branches: CUDA status %d", code);
        return nullptr;
    }
    return Py_BuildValue("(KKKKKK)", reinterpret_cast<unsigned long long>(children[0]),
                         reinterpret_cast<unsigned long long>(children[1]),
                         reinterpret_cast<unsigned long long>(children[2]),
                         reinterpret_cast<unsigned long long>(children[3]),
                         reinterpret_cast<unsigned long long>(children[4]),
                         reinterpret_cast<unsigned long long>(children[5]));
}

PyMethodDef ops[] = {
    {"split", split, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_qmq_cogact_residual", nullptr, -1, ops};

}  // namespace

PyMODINIT_FUNC PyInit__qmq_cogact_residual() { return PyModule_Create(&module); }
