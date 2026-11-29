#include <cuda_runtime.h>
#include <vector>

namespace {

__global__ void cross_cache_reset(int* state) {
    state[0] = 0;
    for (int step = 0; step < 4; ++step) {
        state[1 + step] = 0;
        state[5 + step] = -1;
    }
}

__global__ void cross_cache_check(int* state, int width, int step,
                                  cudaGraphConditionalHandle needed) {
    const bool miss = (step == 0 || state[0] != width);
    state[0] = width;
    state[1 + step] = width;
    state[5 + step] = int(!miss);
    cudaGraphSetConditional(needed, miss);
}

}  // namespace

extern "C" int thor_cross_cache_reset(int* state, cudaStream_t stream) {
    cross_cache_reset<<<1, 1, 0, stream>>>(state);
    return cudaPeekAtLastError();
}

// The caller is already capturing the selected outer width body. Append
// a device IF to that body, then give its child to the projection producer.
extern "C" int thor_cross_cache_split(cudaStream_t stream, int* state,
    int width, int step, cudaGraph_t* parent, cudaGraphNode_t* join, cudaGraph_t* child) {
    if (!state || !parent || !join || !child || step < 0 || step > 3 ||
        width < 2 || width > 8 || width % 2)
        return cudaErrorInvalidValue;
    cudaStreamCaptureStatus mode{};
    size_t count = 0;
    const cudaGraphNode_t* deps = nullptr;
    auto rc = cudaStreamGetCaptureInfo(stream, &mode, nullptr, parent, &deps, nullptr, &count);
    if (rc != cudaSuccess) return rc;
    if (mode != cudaStreamCaptureStatusActive || !*parent) return cudaErrorStreamCaptureInvalidated;
    std::vector<cudaGraphNode_t> tail;
    if (count) tail.assign(deps, deps + count);
    cudaGraph_t ended{};
    rc = cudaStreamEndCapture(stream, &ended);
    if (rc != cudaSuccess) return rc;
    if (ended != *parent) return cudaErrorInvalidValue;

    cudaGraphConditionalHandle handle{};
    rc = cudaGraphConditionalHandleCreate(&handle, *parent);
    if (rc != cudaSuccess) return rc;
    cudaGraphNode_t check{};
    cudaKernelNodeParams kernel{};
    void* args[] = {&state, &width, &step, &handle};
    kernel.func = reinterpret_cast<void*>(cross_cache_check);
    kernel.gridDim = dim3(1);
    kernel.blockDim = dim3(1);
    kernel.kernelParams = args;
    rc = cudaGraphAddKernelNode(&check, *parent, tail.data(), tail.size(), &kernel);
    if (rc != cudaSuccess) return rc;

    cudaGraphNodeParams cond{};
    cond.type = cudaGraphNodeTypeConditional;
    cond.conditional.handle = handle;
    cond.conditional.type = cudaGraphCondTypeIf;
    cond.conditional.size = 1;
    rc = cudaGraphAddNode(join, *parent, &check, nullptr, 1, &cond);
    if (rc != cudaSuccess) return rc;
    *child = cond.conditional.phGraph_out[0];
    return cudaStreamBeginCaptureToGraph(stream, *child, nullptr, nullptr, 0,
                                         cudaStreamCaptureModeRelaxed);
}

extern "C" int thor_cross_cache_resume(cudaStream_t stream, cudaGraph_t parent,
                                         cudaGraphNode_t join, cudaGraph_t child) {
    cudaGraph_t ended{};
    auto rc = cudaStreamEndCapture(stream, &ended);
    if (rc != cudaSuccess) return rc;
    if (ended != child) return cudaErrorInvalidValue;
    return cudaStreamBeginCaptureToGraph(stream, parent, &join, nullptr, 1,
                                         cudaStreamCaptureModeRelaxed);
}
