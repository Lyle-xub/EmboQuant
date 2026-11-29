#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

template <typename T>
__global__ void activate(const T* gate, const T* up, __nv_bfloat16* output, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;

    const float x = float(gate[i]);
    if (up) {
        // Preserve the producer's intermediate rounding before BF16 ingress.
        const T silu = T(x / (1.f + expf(-x)));
        output[i] = __nv_bfloat16(float(T(float(silu) * float(up[i]))));
    } else {
        const float gelu = .5f * x * (1.f + tanhf(.7978845608f * (x + .044715f * x * x * x)));
        output[i] = __nv_bfloat16(float(T(gelu)));
    }
}

}  // namespace

extern "C" int qmq_fragment_activate(const void* gate, const void* up, __nv_bfloat16* output,
                                     int count, int dtype, cudaStream_t stream) {
    if (!gate || !output || count <= 0) return cudaErrorInvalidValue;
    const int blocks = (count - 1) / 256 + 1;
    switch (dtype) {
        case 0:
            activate<<<blocks, 256, 0, stream>>>(static_cast<const float*>(gate),
                static_cast<const float*>(up), output, count);
            break;
        case 1:
            activate<<<blocks, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(gate),
                static_cast<const __nv_bfloat16*>(up), output, count);
            break;
        case 2:
            activate<<<blocks, 256, 0, stream>>>(static_cast<const __half*>(gate),
                static_cast<const __half*>(up), output, count);
            break;
        default:
            return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
