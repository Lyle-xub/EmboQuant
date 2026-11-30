// Typed adapters for the shipped SM120 Fragment C ABI.
#include "python_call.hpp"
#include <array>
#include <cstdint>

struct CUstream_st;
struct __nv_bfloat16;
using Stream = CUstream_st*;

#ifdef QMQ_FRAGMENT_DRIVER
extern "C" int flashrt_fragment_pack(const std::uint32_t*, std::uint32_t*, int, int, int, int, Stream);
extern "C" int flashrt_fragment_open(const char*, const char*, const int*, void**);
extern "C" int flashrt_fragment_launch(void*, void*, void*, void*, void*, void*, void*, void*, int, Stream);

static PyObject* open_fragment(PyObject*, PyObject* args) {
    const char *path, *symbol;
    PyObject* parameters;
    if (!PyArg_ParseTuple(args, "ssO", &path, &symbol, &parameters)) return nullptr;
    std::array<int, 20> packed{};
    PyObject* sequence = PySequence_Fast(parameters, "Expected Fragment ABI parameters");
    if (!sequence) return nullptr;
    if (PySequence_Fast_GET_SIZE(sequence) != static_cast<Py_ssize_t>(packed.size())) {
        Py_DECREF(sequence);
        PyErr_SetString(PyExc_ValueError, "Expected 20 Fragment ABI parameters");
        return nullptr;
    }
    for (std::size_t i = 0; i < packed.size(); ++i)
        packed[i] = qmq::unbox<int>(PySequence_Fast_GET_ITEM(sequence, i));
    Py_DECREF(sequence);
    if (PyErr_Occurred()) return nullptr;
    void* handle = nullptr;
    const int status = flashrt_fragment_open(path, symbol, packed.data(), &handle);
    if (status) {
        PyErr_Format(PyExc_RuntimeError, "Open QMQ Fragment kernel failed with CUDA status %d", status);
        return nullptr;
    }
    return PyLong_FromVoidPtr(handle);
}
#endif

#ifdef QMQ_FRAGMENT_COPY
extern "C" int cudaMemcpy2DAsync(void*, std::size_t, const void*, std::size_t, std::size_t, std::size_t, int, Stream);
static int copy_device(void* destination, std::size_t dst_pitch, const void* source, std::size_t src_pitch,
                       std::size_t width, std::size_t height, Stream stream) {
    constexpr int device_to_device = 3;
    return cudaMemcpy2DAsync(destination, dst_pitch, source, src_pitch, width, height, device_to_device, stream);
}
#endif

#ifdef QMQ_FRAGMENT_INGRESS
extern "C" int qmq_fragment_activate(const void*, const void*, __nv_bfloat16*, int, int, Stream);
#endif

static PyMethodDef methods[] = {
#ifdef QMQ_FRAGMENT_DRIVER
    {"open", open_fragment, METH_VARARGS, nullptr},
    QMQ_ENTRY("pack", flashrt_fragment_pack),
    QMQ_ENTRY("launch", flashrt_fragment_launch),
#endif
#ifdef QMQ_FRAGMENT_COPY
    QMQ_ENTRY("copy_device", copy_device),
#endif
#ifdef QMQ_FRAGMENT_INGRESS
    QMQ_ENTRY("activate", qmq_fragment_activate),
#endif
    {nullptr, nullptr, 0, nullptr},
};

static PyModuleDef module = {PyModuleDef_HEAD_INIT, "_qmq_rtx_fragment", nullptr, -1, methods};
PyMODINIT_FUNC PyInit__qmq_rtx_fragment() { return PyModule_Create(&module); }
