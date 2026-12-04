#include "emboquant/api.h"
#include <pybind11/pybind11.h>
#include <cstring>
#include <string>

namespace py = pybind11;
template<class Args, int (*Launch)(const Args*, void*)>
void enqueue(py::bytes descriptor, uintptr_t stream) {
    char *data;
    Py_ssize_t size;
    if (PyBytes_AsStringAndSize(descriptor.ptr(), &data, &size) != 0)
        throw py::error_already_set();
    if (size != sizeof(Args))
        throw py::value_error("descriptor size does not match the EmboQuant ABI");
    Args args;
    std::memcpy(&args, data, sizeof(args));
    int err = Launch(&args, reinterpret_cast<void*>(stream));
    if (err) throw std::runtime_error(ms_error_string(err));
}

PYBIND11_MODULE(_emboquant_thor, m) {
    m.doc() = "Thin Python transport for host descriptors and CUDA stream handles.";
    m.def("abi_version", &ms_abi_version);
    m.def("gemm", &enqueue<MsGemm, ms_gemm>);
    m.def("produce", &enqueue<MsProducer, ms_produce>);
}
