#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <limits>
using T=at::Tensor;
using O=std::optional<T>;
void amv_launch(T,T,T,T,O,O,T,int,int,int,int,bool);
void checked(T x,at::ScalarType dtype,int ndim) {
 TORCH_CHECK(x.is_cuda() && x.scalar_type()==dtype && x.dim()==ndim && x.is_contiguous(),"Expected contiguous CUDA tensor with supported dtype/rank");
 TORCH_CHECK(!x.requires_grad() && x.numel()>0 && x.numel()<=std::numeric_limits<int>::max(),"Nonempty, 32-bit indexed inference tensors required");
}
T run(T xt,T p,T s,T a,O bias,O mask,int g,int qg,int fixed,int impl,bool legacy_empty_splits=false) {
 checked(xt,at::kFloat,2);checked(p,at::kByte,3);checked(s,at::kFloat,3);checked(a,at::kFloat,3);
 TORCH_CHECK((g==2 || g==4) && qg>0 && qg%g==0 && impl>=0 && impl<=7,"Unsupported g/QG/implementation");
 TORCH_CHECK((impl!=4 && impl!=5 && impl!=7) || qg==128,"Native qgroup_lut specializes QG=128; use NVRTC for other quantization groups");
 auto K=xt.size(0),N=xt.size(1),E=p.size(0),M=p.size(2),B=(K+qg-1)/qg;
 TORCH_CHECK(E>=1 && E<=4 && fixed>=1 && fixed<=E && p.size(1)==(K+g-1)/g,"Invalid packed shape or fixed slices");
 TORCH_CHECK(s.size(0)==E && s.size(1)==(impl>=5?B:M) && s.size(2)==(impl>=5?M:B) && s.sizes()==a.sizes(),"Scale/offset shape mismatch");
 TORCH_CHECK(xt.device()==p.device() && xt.device()==s.device() && xt.device()==a.device(),"Device mismatch");
 if(bias) {checked(*bias,at::kFloat,1);TORCH_CHECK(bias->size(0)==M && bias->device()==xt.device(),"Bias mismatch");}
 if(mask) {checked(*mask,at::kBool,2);TORCH_CHECK(mask->size(0)==N && mask->size(1)==E && mask->device()==xt.device(),"Mask mismatch");
   TORCH_CHECK(mask->select(1,0).all().item<bool>(),"Base slice must always be active");}
 TORCH_CHECK(N*M<=std::numeric_limits<int>::max(),"Output indexing overflow");
 TORCH_CHECK((impl!=5 && impl!=7) || 8*N*M<=std::numeric_limits<int>::max(),"Split-K output indexing overflow");
 c10::cuda::CUDAGuard guard(xt.device());
 auto y=at::empty({N,M},xt.options());
 amv_launch(xt,p,s,a,bias,mask,y,g,qg,fixed,impl,legacy_empty_splits);
 return y;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("run",&run,pybind11::arg("xt"),pybind11::arg("p"),pybind11::arg("s"),pybind11::arg("a"),pybind11::arg("bias"),pybind11::arg("mask"),pybind11::arg("g"),pybind11::arg("qg"),pybind11::arg("fixed"),pybind11::arg("impl"),pybind11::arg("legacy_empty_splits")=false);}
