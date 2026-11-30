// The released four-width action router with two causal DiT reuse branches.
#include "graph_compat.cu"

namespace {

__global__ void choose_residual(const __nv_bfloat16* x, int n, const float* mlp,
                                const float* scale, const float* bias, int slot, int* desired,
                                float* features, const int* forced, const int* cross,
                                int* tags, int* kinds, int* sources, bool adjacent,
                                cudaGraphConditionalHandle handle) {
    const int chosen = score_width(x, n, mlp, scale, bias, slot, features, forced);
    if (chosen < 0) return;
    const int width = 2 * (chosen + 1), step = slot - 83;
    desired[slot] = width;
    int kind = 0;
    if (*forced < 0 && *cross && step < 6 && tags[step] == width) kind = 2;
    else if (*forced < 0 && adjacent && step > 0 && tags[step - 1] == width) kind = 1;
    kinds[step] = kind;
    sources[step] = kind == 2 ? tags[step] : kind == 1 ? tags[step - 1] : 0;
    tags[step] = kind ? 0 : width;
    cudaGraphSetConditional(handle, kind ? 3 + kind : chosen);
}

}  // namespace

extern "C" int cogact_residual_switch(RoutedGraph* state, const __nv_bfloat16* x, int n,
                                       const float* mlp, const float* scale, const float* bias,
                                       int slot, int* desired, float* features, const int* forced,
                                       const int* cross, int* tags, int* kinds, int* sources,
                                       bool adjacent, cudaGraph_t* children) {
    if (slot < 83 || slot >= 93) return cudaErrorInvalidValue;
    cudaGraphConditionalHandle handle{};
    auto status = cudaGraphConditionalHandleCreate(&handle, state->graph);
    if (status != cudaSuccess) return status;
    void* args[] = {&x, &n, &mlp, &scale, &bias, &slot, &desired, &features, &forced, &cross,
                    &tags, &kinds, &sources, &adjacent, &handle};
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(choose_residual);
    params.gridDim = dim3(1);
    params.blockDim = dim3(score_threads);
    params.kernelParams = args;
    cudaGraphNode_t scored{}, join{};
    status = cudaGraphAddKernelNode(&scored, state->graph, state->tail.data(), state->tail.size(), &params);
    if (status != cudaSuccess) return status;
    status = conditional(state->graph, &scored, 1, handle, cudaGraphCondTypeSwitch, 6, &join, children);
    if (status == cudaSuccess) state->tail.assign(1, join);
    return status;
}
