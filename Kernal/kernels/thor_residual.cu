// Conditional residual reuse for FP16 action stacks on Thor.
#include <cuda_fp16.h>
#include "capture_if.cuh"

namespace {

// Layout: fresh widths, prior-query candidate widths, reuse kinds, adjacent and cross flags.
__global__ void begin_query(int* state, int steps, int cross_steps, bool enabled, bool cross) {
    for (int i = 0; i < cross_steps; ++i) state[steps + i] = state[i];
    for (int i = 0; i < steps; ++i) {
        state[i] = 0;
        state[steps + cross_steps + i] = -1;
    }
    state[2 * steps + cross_steps] = enabled;
    state[2 * steps + cross_steps + 1] = enabled && cross;
}

__global__ void select_residual(int* state, int step, int width, int steps, int cross_steps,
                                bool adjacent, cudaGraphConditionalHandle handle) {
    const bool cross_hit = step < cross_steps && state[2 * steps + cross_steps + 1]
                                    && state[steps + step] == width;
    const bool step_hit = adjacent && step > 0 && state[2 * steps + cross_steps]
                                    && state[step - 1] == width;
    const int kind = cross_hit ? 1 : step_hit ? 2 : 0;
    state[steps + cross_steps + step] = kind;
    state[step] = kind ? 0 : width;
    cudaGraphSetConditional(handle, kind == 0);
}

__global__ void publish_residual(const half2* hidden, const half2* before, half2* output, int pairs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pairs) output[i] = __hsub2(hidden[i], before[i]);
}

__global__ void apply_residual(const int* kind, half2* hidden, const half2* cross,
                               const half2* adjacent, int pairs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pairs && *kind) hidden[i] = __hadd2(hidden[i], (*kind == 1 ? cross : adjacent)[i]);
}

}  // namespace

extern "C" int qmq_residual_begin(int* state, int steps, int cross_steps, bool enabled, bool cross,
                                   cudaStream_t stream) {
    begin_query<<<1, 1, 0, stream>>>(state, steps, cross_steps, enabled, cross);
    return cudaPeekAtLastError();
}

extern "C" int qmq_residual_split(cudaStream_t stream, int* state, int step, int width, int steps,
                                   int cross_steps, bool adjacent, cudaGraph_t* parent,
                                   cudaGraphNode_t* join, cudaGraph_t* child) {
    if (step < 0 || step >= steps || width < 2 || width > 8 || width % 2)
        return cudaErrorInvalidValue;
    cudaGraphConditionalHandle handle{};
    void* args[] = {&state, &step, &width, &steps, &cross_steps, &adjacent, &handle};
    return capture_if(stream, reinterpret_cast<void*>(select_residual), args, &handle, parent, join, child);
}

extern "C" int qmq_residual_snapshot(cudaStream_t stream, const void* hidden, void* before, int elements) {
    return cudaMemcpyAsync(before, hidden, elements * sizeof(half), cudaMemcpyDeviceToDevice, stream);
}

extern "C" int qmq_residual_finish(cudaStream_t stream, cudaGraph_t parent, cudaGraphNode_t join,
                                    cudaGraph_t child, const int* kind, half2* hidden,
                                    const half2* before, half2* saved, const half2* cross,
                                    const half2* adjacent, int pairs) {
    const int blocks = (pairs + 255) / 256;
    publish_residual<<<blocks, 256, 0, stream>>>(hidden, before, saved, pairs);
    auto status = cudaPeekAtLastError();
    if (status != cudaSuccess) return status;
    cudaGraph_t actual{};
    status = cudaStreamEndCapture(stream, &actual);
    if (status != cudaSuccess) return status;
    if (actual != child) return cudaErrorInvalidValue;
    status = cudaStreamBeginCaptureToGraph(stream, parent, &join, nullptr, 1, cudaStreamCaptureModeRelaxed);
    if (status != cudaSuccess) return status;
    apply_residual<<<blocks, 256, 0, stream>>>(kind, hidden, cross, adjacent, pairs);
    return cudaPeekAtLastError();
}
