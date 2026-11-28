#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <optional>
#include "direct_ternary.cu"
#include "build_lut.cu"
#include "lookup_lut.cu"
#include "fused_vec_lut.cu"

void launch_direct(at::Tensor x, at::Tensor p, std::optional<at::Tensor> a,
                   at::Tensor y, int g) {
    const int N = x.size(0), K = x.size(1), M = p.size(1);
    direct_naive<<<(y.numel() + 127) / 128, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), p.data_ptr<unsigned char>(), a ? a->data_ptr<float>() : nullptr,
        y.data_ptr<float>(), N, M, K, g);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_build(at::Tensor x, at::Tensor l, int g) {
    build_global_lut<<<(l.numel() + 127) / 128, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), l.data_ptr<float>(), x.size(0), x.size(1), g);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void launch_lookup(at::Tensor l, at::Tensor p, std::optional<at::Tensor> a,
                   at::Tensor y, int g) {
    lookup_global_lut<<<(y.numel() + 127) / 128, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
        l.data_ptr<float>(), p.data_ptr<unsigned char>(), a ? a->data_ptr<float>() : nullptr,
        y.data_ptr<float>(), y.size(0), y.size(1), p.size(0), g);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_fused(at::Tensor xt, at::Tensor p, std::optional<at::Tensor> a,
                  at::Tensor yt, int g) {
    int K = xt.size(0), N = xt.size(1), M = p.size(1);
    int shared = (g == 3 ? 27 : (g == 4 ? 81 : 243)) * 32 * sizeof(float);
    cudaDeviceProp prop;
    C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, xt.get_device()));
    TORCH_CHECK(shared <= prop.sharedMemPerBlock,
                "fused_v1 shared memory exceeds device limit");
    fused_v1<<<dim3((M + 15) / 16, (N + 31) / 32), 128, shared, c10::cuda::getCurrentCUDAStream()>>>(
        xt.data_ptr<float>(), p.data_ptr<unsigned char>(), a ? a->data_ptr<float>() : nullptr,
        yt.data_ptr<float>(), N, M, K, g);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
