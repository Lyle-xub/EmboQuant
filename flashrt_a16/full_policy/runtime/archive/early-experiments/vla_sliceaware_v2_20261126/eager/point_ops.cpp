#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>

using at::Tensor;
std::tuple<Tensor,Tensor> rotate_cuda(const Tensor&,const Tensor&,const Tensor&,const Tensor&);
Tensor rms_cuda(const Tensor&,const Tensor&,double,bool);
Tensor affine_cuda(const Tensor&,const Tensor&,const Tensor&,bool);

Tensor moments(const Tensor &x,double eps) {
    auto floats=x.to(at::kFloat);
    return (floats.square().mean(-1,true)+eps).rsqrt();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("rotate",&rotate_cuda,pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("moments",&moments,pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("affine",&affine_cuda,pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("rms",&rms_cuda,pybind11::call_guard<pybind11::gil_scoped_release>());
}
