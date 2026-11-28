#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <limits>

using torch::Tensor;
using OptionalTensor = std::optional<Tensor>;
void launch_direct(Tensor, Tensor, OptionalTensor, Tensor, int);
void launch_build(Tensor, Tensor, int);
void launch_lookup(Tensor, Tensor, OptionalTensor, Tensor, int);
void launch_fused(Tensor, Tensor, OptionalTensor, Tensor, int);

void check_tensor(const Tensor& x, at::ScalarType dtype, int ndim, const char* name) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == dtype && x.dim() == ndim && x.is_contiguous(),
                name, " must be a contiguous CUDA tensor with the required dtype and rank");
    TORCH_CHECK(x.numel() > 0 && x.numel() <= std::numeric_limits<int>::max(),
                name, " must be nonempty and fit 32-bit dimensions");
    TORCH_CHECK(!x.requires_grad(), "inference only: gradients are unsupported");
}
void check_packed(const Tensor& x, const Tensor& p, const OptionalTensor& a, int g, int K) {
    TORCH_CHECK(g >= 3 && g <= 5 && K > 0, "g must be 3/4/5 and K positive");
    check_tensor(p, at::kByte, 2, "packed weights");
    TORCH_CHECK(p.size(0) == (K + g - 1) / g, "packed group dimension mismatch");
    TORCH_CHECK(x.device() == p.device(), "X and packed weights device mismatch");
    if (a) {
        check_tensor(*a, at::kFloat, 1, "alpha");
        TORCH_CHECK(a->device() == x.device() && a->size(0) == p.size(1), "alpha must be [M] on X device");
    }
}
Tensor direct(Tensor x, Tensor p, OptionalTensor a, int g) {
    check_tensor(x, at::kFloat, 2, "X");
    check_packed(x, p, a, g, x.size(1));
    c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty({x.size(0), p.size(1)}, x.options());
    launch_direct(x, p, a, y, g);
    return y;
}
Tensor build_lut(Tensor x, int g, int64_t max_bytes) {
    check_tensor(x, at::kFloat, 2, "X");
    TORCH_CHECK(g >= 3 && g <= 5, "g must be 3/4/5");
    int64_t G = (x.size(1) + g - 1) / g, Q = g == 3 ? 27 : (g == 4 ? 81 : 243);
    TORCH_CHECK(G * Q * x.size(0) * 4 <= max_bytes, "global LUT exceeds max_bytes");
    c10::cuda::CUDAGuard guard(x.device());
    auto l = torch::empty({G, Q, x.size(0)}, x.options());
    launch_build(x, l, g);
    return l;
}
Tensor lookup_lut(Tensor l, Tensor p, OptionalTensor a, int g, int K) {
    check_tensor(l, at::kFloat, 3, "LUT");
    check_packed(l, p, a, g, K);
    TORCH_CHECK(l.size(0) == p.size(0) && l.size(1) == (g == 3 ? 27 : (g == 4 ? 81 : 243)),
                "LUT shape must be [G,3**g,N]");
    c10::cuda::CUDAGuard guard(l.device());
    auto y = torch::empty({l.size(2), p.size(1)}, l.options());
    launch_lookup(l, p, a, y, g);
    return y;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("direct", &direct);
    m.def("build_lut", &build_lut);
    m.def("lookup_lut", &lookup_lut);
    m.def("fused", [](Tensor xt, Tensor p, OptionalTensor a, int g) {
        check_tensor(xt, at::kFloat, 2, "XT");
        check_packed(xt, p, a, g, xt.size(0));
        c10::cuda::CUDAGuard guard(xt.device());
        auto yt = torch::empty({p.size(1), xt.size(1)}, xt.options());
        launch_fused(xt, p, a, yt, g);
        return yt;
    });
}
