// Typed cuBLASLt bindings for the RTX GR00T FP8 compatibility path.
#include "python_call.hpp"

struct CUstream_st;
using Stream = CUstream_st*;

extern "C" {
int flashrt_tn_create(void**);
int flashrt_tn_transpose(const void*, void*, int, int, Stream);
int flashrt_tn_fp16(void*, const void*, const void*, void*, int, int, int,
                    const float*, const float*, Stream);
size_t cublasLtGetVersion();
}

namespace {

#ifdef QMQ_RTX_GROOT_TN
PyObject* create(PyObject*, PyObject*) {
    void* handle = nullptr;
    const int code = flashrt_tn_create(&handle);
    if (code) {
        PyErr_Format(PyExc_RuntimeError, "GR00T FP8 TN creation failed with status %d", code);
        return nullptr;
    }
    return PyLong_FromVoidPtr(handle);
}
#endif

PyMethodDef ops[] = {
#ifdef QMQ_RTX_GROOT_LT
    QMQ_ENTRY("cublasLtGetVersion", cublasLtGetVersion),
#endif
#ifdef QMQ_RTX_GROOT_TN
    {"create", create, METH_NOARGS, nullptr},
    QMQ_ENTRY("flashrt_tn_transpose", flashrt_tn_transpose),
    QMQ_ENTRY("flashrt_tn_fp16", flashrt_tn_fp16),
#endif
    {nullptr, nullptr, 0, nullptr},
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_qmq_rtx_groot", nullptr, -1, ops};

}  // namespace

PyMODINIT_FUNC PyInit__qmq_rtx_groot() { return PyModule_Create(&module); }
