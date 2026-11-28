// Keep the exact registered Humming GEMM. Bind weight, scale, center and bias
// once, with fresh output per call and reduction locks owned by the CUDA stream.
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <mutex>
#include <optional>
#include <unordered_map>

using Tensor = at::Tensor;
using Optional = std::optional<Tensor>;
using Launch = Tensor(Tensor, Tensor, Tensor, Tensor, Optional, Optional, Optional,
                      Optional, Optional, Optional, Optional, Optional, Optional,
                      Optional, Optional, int64_t, int64_t, bool);

class BoundProjection {
 public:
  BoundProjection(Tensor configs, Tensor words, Tensor scale, Tensor center, Optional bias,
                  int64_t input_columns, int64_t output_columns, int64_t padded_input, int64_t lock_words,
                  bool prepared)
      : configs_(configs), words_(words), scale_(scale), center_(center), bias_(bias),
        input_(input_columns), output_(output_columns), padded_input_(padded_input),lock_words_(lock_words),
        launch_(c10::Dispatcher::singleton().findSchemaOrThrow(
            prepared ? "humming::launch_prepared_kernel" : "humming::launch_kernel","").typed<Launch>()) {
    TORCH_CHECK(input_>0 && output_>0 && words_.is_cuda() && words_.scalar_type()==at::kInt &&
                words_.is_contiguous() && padded_input_>=input_, "Incompatible MoBiQuant width binding");
    TORCH_CHECK(configs_.device().is_cpu() && configs_.scalar_type()==at::kLong && configs_.is_contiguous(),
                "Invalid Humming dispatch table");
  }

  Tensor run(const Tensor &x) {
    TORCH_CHECK(x.dim()>0 && x.size(-1)==input_ && x.is_floating_point() && x.device()==words_.device(),
                "MoBiQuant input width, device or dtype changed");
    auto shape=x.sizes().vec();
    shape.back()=output_;
    if (x.numel()==0) return at::empty(shape,x.options());
    auto flat=x.dim()==2 ? x : x.reshape({-1,input_});
    if (flat.scalar_type()!=at::kBFloat16) flat=flat.to(at::kBFloat16);
    if (!flat.is_contiguous()) flat=flat.contiguous();
    if (padded_input_!=input_) flat=at::constant_pad_nd(flat,{0,padded_input_-input_},0);
    auto stream=c10::cuda::getCurrentCUDAStream(x.get_device());
    auto locks=get_locks(stream);
    auto y=launch_.call(configs_,flat,words_,scale_,{}, {}, {},center_,bias_,{}, {}, {}, {}, {},locks,1,0,true);
    if (y.size(1)!=output_) y=y.narrow(1,0,output_);
    if (x.dim()!=2) y=y.reshape(shape);
    if (y.scalar_type()!=x.scalar_type()) y=y.to(x.scalar_type());
    return y;
  }

  size_t streams() const { std::lock_guard<std::mutex> guard(mutex_);return locks_.size(); }

 private:
  Tensor get_locks(const c10::cuda::CUDAStream &stream) {
    const auto id=stream.id();
    std::lock_guard<std::mutex> guard(mutex_);
    auto it=locks_.find(id);
    if (it!=locks_.end()) return it->second;
    return locks_.emplace(id,at::zeros({lock_words_},words_.options())).first->second;
  }
  Tensor configs_,words_,scale_,center_;
  Optional bias_;
  int64_t input_,output_,padded_input_,lock_words_;
  c10::TypedOperatorHandle<Launch> launch_;
  mutable std::mutex mutex_;
  std::unordered_map<c10::StreamId,Tensor> locks_;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  namespace py=pybind11;
  py::class_<BoundProjection>(m,"BoundProjection")
      .def(py::init<Tensor,Tensor,Tensor,Tensor,Optional,int64_t,int64_t,int64_t,int64_t,bool>())
      .def("run",&BoundProjection::run,py::call_guard<py::gil_scoped_release>())
      .def("streams",&BoundProjection::streams);
}
