// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <cuda.h>
#include <map>
#include <mutex>
#include <limits>
using at::Tensor;
using DriverLaunch=int(*)(void*,void*,void*,void*,void*,void*,void*,void*,int,CUstream);

class FragmentBound {
    DriverLaunch fn_;
    Tensor words_,scales_,zeros_;
    std::optional<Tensor> bias_;
    int k_,n_;
    std::map<int,uintptr_t> selection_,exact_;
    std::map<CUstream,Tensor> locks_;
    std::mutex mutex_;
public:
    FragmentBound(uintptr_t fn,Tensor w,Tensor s,Tensor z,std::optional<Tensor> bias,int k,int n,
                  std::map<int,uintptr_t> routes,std::map<int,uintptr_t> exact):fn_(reinterpret_cast<DriverLaunch>(fn)), words_(w),
            scales_(s),zeros_(z),bias_(bias),k_(k),n_(n),selection_(std::move(routes)),exact_(std::move(exact)){
        TORCH_CHECK(!selection_.empty() && k>0 && k%128==0 && n>0 && n%64==0,"Invalid frozen fragment geometry");
        TORCH_CHECK(w.is_cuda() && w.scalar_type()==at::kInt && w.is_contiguous() &&
            w.sizes()==at::IntArrayRef({4,k/16,n}),"Invalid SM120 fragment plane tensor");
        for(auto& meta:{s,z})TORCH_CHECK(meta.device()==w.device() && meta.is_contiguous() &&
            meta.scalar_type()==at::kBFloat16 && meta.sizes()==at::IntArrayRef({k/128,n}),"Invalid affine metadata");
        TORCH_CHECK(!bias || (bias->device()==w.device() && bias->is_contiguous() &&
            bias->scalar_type()==at::kBFloat16 && bias->sizes()==at::IntArrayRef({n})),"Invalid bias");
    }
    Tensor run(const Tensor& x){
        TORCH_CHECK(x.device()==words_.device() && x.is_floating_point() && x.dim() && x.size(-1)==k_,"Invalid fragment input");
        c10::cuda::CUDAGuard guard(x.device());
        auto src=x.scalar_type()==at::kBFloat16?x.contiguous():x.to(at::kBFloat16).contiguous();
        auto shape=x.sizes().vec();shape.back()=n_;
        auto out=at::empty(shape,src.options());
        auto rows=x.numel()/k_;
        if(rows){
            TORCH_CHECK(rows<=std::numeric_limits<int>::max(),"Rows overflow the driver ABI");
            auto s=c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
            Tensor lock;
            {
                std::lock_guard<std::mutex> guard(mutex_);
                auto pos=locks_.find(s);
                if(pos==locks_.end())pos=locks_.emplace(s,at::zeros({2048},words_.options())).first;
                lock=pos->second;
            }
            auto pos=selection_.lower_bound(int(rows));
            if(pos==selection_.end() || (pos!=selection_.begin() && rows-std::prev(pos)->first<=pos->first-rows))--pos;
            auto exact=exact_.find(int(rows));
            int status=fn_(reinterpret_cast<void*>(exact==exact_.end()?pos->second:exact->second),src.data_ptr(),words_.data_ptr(),scales_.data_ptr(),
                           zeros_.data_ptr(),bias_?bias_->data_ptr():nullptr,out.data_ptr(),lock.data_ptr(),int(rows),s);
            TORCH_CHECK(status==0,"FlashRT fragment launch error ",status);
        }
        return x.scalar_type()==at::kBFloat16?out:out.to(x.scalar_type());
    }
};
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
    namespace py=pybind11;
    py::class_<FragmentBound>(m,"FragmentBound").def(py::init<uintptr_t,Tensor,Tensor,Tensor,std::optional<Tensor>,
         int,int,std::map<int,uintptr_t>,std::map<int,uintptr_t>>()).def("run",&FragmentBound::run,py::call_guard<py::gil_scoped_release>());
}
