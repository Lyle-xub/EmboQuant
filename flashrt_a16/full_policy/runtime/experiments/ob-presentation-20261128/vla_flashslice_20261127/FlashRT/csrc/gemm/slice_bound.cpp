// SPDX-License-Identifier: Apache-2.0
// Torch tensor ingress to FlashRT's native C ABI. The device kernel and its
// stream always belong to the caller's real eager or CUDA Graph invocation.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <cuda_runtime_api.h>
#include <unordered_map>

using at::Tensor;
using Function=int(*)(const void*,const int32_t*,const void*,const void*,const void*,void*,
                      int,int,int,int,int,cudaStream_t,int);

class Bound {
 public:
  Bound(uintptr_t func,Tensor words,Tensor scales,Tensor centers,std::optional<Tensor> bias,
        int64_t k,int64_t n,int64_t bits,std::unordered_map<int64_t,int> routes)
   :fn_(reinterpret_cast<Function>(func)),words_(words),scales_(scales),centers_(centers),
    bias_(bias),k_(k),n_(n),bits_(bits),routes_(std::move(routes)){
    TORCH_CHECK(words_.is_cuda() && words_.scalar_type()==at::kInt && words_.dim()==3 &&
                words_.is_contiguous() && words_.size(0)==4 && k>0 && n>0 &&
                words_.size(1)==((k+127)/128)*8 && words_.size(2)==((n+7)/8)*8,"Invalid slice bank");
    TORCH_CHECK(bits==2 || bits==4 || bits==6 || bits==8,"Invalid active slice width");
    for(const auto& tensor:{scales_,centers_}){
      TORCH_CHECK(tensor.is_contiguous() && tensor.device()==words_.device() && tensor.scalar_type()==at::kBFloat16 &&
                  tensor.dim()==2 && tensor.size(1)==words_.size(2) && tensor.size(0)==(k+127)/128,"Invalid slice metadata");
    }
    TORCH_CHECK(!bias_ || (bias_->device()==words_.device() && bias_->is_contiguous() &&
                bias_->scalar_type()==at::kBFloat16 && bias_->dim()==1 && bias_->size(0)==n),"Invalid bias");
  }
  Tensor run(const Tensor& x) const{
    TORCH_CHECK(x.is_floating_point() && x.device()==words_.device() && x.dim() && x.size(-1)==k_,"Invalid slice activation");
    c10::cuda::CUDAGuard guard(x.device());
    auto shape=x.sizes().vec();shape.back()=n_;
    auto src=x.scalar_type()==at::kBFloat16 ? x.contiguous() : x.to(at::kBFloat16).contiguous();
    auto out=at::empty(shape,src.options());
    int64_t rows=x.numel()/k_;
    if(rows){
      TORCH_CHECK(rows<=INT_MAX && (rows+15)/16<=65535,"Token grid exceeds the SM120 launch limits");
      auto row=routes_.find(rows);
      auto stream=c10::cuda::getCurrentCUDAStream(x.get_device());
      int status=fn_(src.data_ptr(),words_.data_ptr<int32_t>(),scales_.data_ptr(),centers_.data_ptr(),
                   bias_?bias_->data_ptr():nullptr,out.data_ptr(),rows,n_,k_,words_.size(1)*16,bits_,
                   stream.stream(),row==routes_.end()?0:row->second);
      TORCH_CHECK(status==0,"FlashRT native slice GEMM CUDA status ",status);
    }
    return x.scalar_type()==at::kBFloat16?out:out.to(x.scalar_type());
  }
 private:
  Function fn_;
  Tensor words_,scales_,centers_;
  std::optional<Tensor> bias_;
  int64_t k_,n_,bits_;
  std::unordered_map<int64_t,int> routes_;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
 namespace py=pybind11;
 py::class_<Bound>(m,"Bound").def(py::init<uintptr_t,Tensor,Tensor,Tensor,std::optional<Tensor>,
                                int64_t,int64_t,int64_t,std::unordered_map<int64_t,int>>())
                           .def("run",&Bound::run,py::call_guard<py::gil_scoped_release>());
}
