#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <vector>
#include <cfloat>

struct RoutedGraph {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    cudaStream_t stream{};
    std::vector<cudaGraphNode_t> tail;
};

__global__ void activation_score(const __half* values, int length, float* scores, int slot,
                                 const float* thresholds, int* decisions, const int* forced,
                                 cudaGraphConditionalHandle handle) {
    __shared__ float partials[128];
    unsigned i = threadIdx.x;
    unsigned p = (static_cast<unsigned long long>(i) * length) / blockDim.x;
    float value = __half2float(values[p]);
    partials[i] = value * value;
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride; stride >>= 1) {
        if (i < stride) partials[i] += partials[i + stride];
        __syncthreads();
    }
    if (i == 0) {
        float score = sqrtf(partials[0] / blockDim.x);
        scores[slot] = score;
        if (thresholds) {
            int plan = *forced;
            if (plan < 0) {
                const float* levels = thresholds + slot * 3;
                plan = (score > levels[0]) + (score > levels[1]) + (score > levels[2]);
            }
            decisions[slot] = 2 * (plan + 1);
            cudaGraphSetConditional(handle, plan);
        }
    }
}

__global__ void record_branch(int* actual, int slot, int bits) {
    actual[slot] = bits;
}

extern "C" const char* ir_error(int value) {
    return cudaGetErrorString(static_cast<cudaError_t>(value));
}

extern "C" int ir_new(RoutedGraph** out, cudaStream_t stream) {
    auto* state = new RoutedGraph;
    state->stream = stream;
    auto rc = cudaGraphCreate(&state->graph, 0);
    if (rc != cudaSuccess) {
        delete state;
        return rc;
    }
    *out = state;
    return cudaSuccess;
}

extern "C" int ir_start(RoutedGraph* state) {
    return cudaStreamBeginCaptureToGraph(state->stream, state->graph, state->tail.data(), nullptr,
                                         state->tail.size(), cudaStreamCaptureModeRelaxed);
}

extern "C" int ir_stop(RoutedGraph* state) {
    cudaStreamCaptureStatus status;
    const cudaGraphNode_t* deps = nullptr;
    size_t count = 0;
    auto rc = cudaStreamGetCaptureInfo(state->stream, &status, nullptr, nullptr, &deps, nullptr, &count);
    if (rc != cudaSuccess) return rc;
    if (status != cudaStreamCaptureStatusActive) return cudaErrorStreamCaptureInvalidated;
    if (count) {
        state->tail.assign(deps, deps + count);
    }
    cudaGraph_t returned;
    return cudaStreamEndCapture(state->stream, &returned);
}

extern "C" int ir_switch(RoutedGraph* state, const __half* values, int length, float* scores, int slot,
                         const float* thresholds, int* decisions, const int* forced, cudaGraph_t* bodies) {
    cudaGraphConditionalHandle handle;
    auto rc = cudaGraphConditionalHandleCreate(&handle, state->graph);
    if (rc != cudaSuccess) return rc;
    void* args[] = {&values, &length, &scores, &slot, &thresholds, &decisions, &forced, &handle};
    cudaKernelNodeParams router{};
    router.func = reinterpret_cast<void*>(activation_score);
    router.gridDim = dim3(1);
    router.blockDim = dim3(128);
    router.kernelParams = args;
    cudaGraphNode_t node;
    rc = cudaGraphAddKernelNode(&node, state->graph, state->tail.data(), state->tail.size(), &router);
    if (rc != cudaSuccess) return rc;

    cudaGraphNodeParams opts{};
    opts.type = cudaGraphNodeTypeConditional;
    opts.conditional.handle = handle;
    opts.conditional.type = cudaGraphCondTypeSwitch;
    opts.conditional.size = 4;
    cudaGraphNode_t conditional;
    rc = cudaGraphAddNode(&conditional, state->graph, &node, nullptr, 1, &opts);
    if (rc != cudaSuccess) return rc;

    for (int i = 0; i < 4; ++i) bodies[i] = opts.conditional.phGraph_out[i];
    state->tail.assign(1, conditional);
    return cudaSuccess;
}

extern "C" int ir_branch_start(cudaStream_t stream, cudaGraph_t body) {
    return cudaStreamBeginCaptureToGraph(stream, body, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed);
}

extern "C" int ir_branch_stop(cudaStream_t stream) {
    cudaGraph_t graph;
    return cudaStreamEndCapture(stream, &graph);
}

extern "C" int ir_record(int* actual, int slot, int bits, cudaStream_t stream) {
    record_branch<<<1, 1, 0, stream>>>(actual, slot, bits);
    return cudaGetLastError();
}

extern "C" int ir_probe(const __half* values, int length, float* scores, int slot, cudaStream_t stream) {
    activation_score<<<1, 128, 0, stream>>>(values, length, scores, slot, nullptr, nullptr, nullptr, 0);
    return cudaGetLastError();
}

extern "C" int ir_instantiate(RoutedGraph* state, size_t* nodes) {
    auto rc = cudaGraphGetNodes(state->graph, nullptr, nodes);
    if (rc != cudaSuccess) return rc;
    return cudaGraphInstantiate(&state->exec, state->graph, 0);
}

extern "C" int ir_replay(RoutedGraph* state) {
    return cudaGraphLaunch(state->exec, state->stream);
}

__global__ void tiny_activation_router(const __half* values, int length,
                                      const float* network, const float* scales,
                                      const float* output_bias, int slot, int* desired,
                                      float* diagnostics, int* forced,
                                      cudaGraphConditionalHandle handle) {
    __shared__ float samples[128];
    __shared__ float features[8];
    int t = threadIdx.x;
    int at = (static_cast<unsigned long long>(t) * length) / blockDim.x;
    float value = __half2float(values[at]);
    samples[t] = value * value;
    __syncthreads();
    if (t < 8) {
        float sum = 0.0f;
        for (int j = 0; j < 16; ++j) sum += samples[16*t+j];
        features[t] = sum * scales[slot] / 16.f;
        if (diagnostics) diagnostics[8*slot+t] = features[t];
    }
    __syncthreads();
    if (t != 0) return;
    float hidden[4];
    for (int h = 0; h < 4; ++h) {
        float value = network[32+h];
        for (int f = 0; f < 8; ++f) value = fmaf(network[h*8+f],features[f],value);
        hidden[h] = fmaxf(value,0.f);
    }
    int plan = 0;
    float best = -FLT_MAX;
    for (int k = 0; k < 4; ++k) {
        float logit = output_bias[4*slot+k];
        for (int h = 0; h < 4; ++h) logit = fmaf(network[36+4*k+h],hidden[h],logit);
        if (logit > best) { best = logit; plan = k; }
    }
    int force = *forced;
    if (force >= 0) plan = force;
    desired[slot] = 2*(plan+1);
    cudaGraphSetConditional(handle,plan);
}

extern "C" int ir_activation_mlp_switch(RoutedGraph* state, const __half* ptr, int length,
                                        const float* network, const float* scales, const float* bias,
                                        int slot, int* desired, float* features, int* forced,
                                        cudaGraph_t* bodies) {
    cudaGraphConditionalHandle handle;
    auto rc=cudaGraphConditionalHandleCreate(&handle,state->graph);
    if (rc!=cudaSuccess) return rc;
    void* args[]={&ptr,&length,&network,&scales,&bias,&slot,&desired,&features,&forced,&handle};
    cudaKernelNodeParams router{};
    router.func=reinterpret_cast<void*>(tiny_activation_router);
    router.gridDim=dim3(1);
    router.blockDim=dim3(128);
    router.kernelParams=args;
    cudaGraphNode_t scorer;
    rc=cudaGraphAddKernelNode(&scorer,state->graph,state->tail.data(),state->tail.size(),&router);
    if (rc!=cudaSuccess) return rc;
    cudaGraphNodeParams opts{};
    opts.type=cudaGraphNodeTypeConditional;
    opts.conditional.handle=handle;
    opts.conditional.type=cudaGraphCondTypeSwitch;
    opts.conditional.size=4;
    cudaGraphNode_t cond;
    rc=cudaGraphAddNode(&cond,state->graph,&scorer,nullptr,1,&opts);
    if (rc!=cudaSuccess) return rc;
    for (int i=0;i<4;++i) bodies[i]=opts.conditional.phGraph_out[i];
    state->tail.assign(1,cond);
    return cudaSuccess;
}

__global__ void normalize_cameras(const unsigned char* input, const __nv_bfloat16* table,
                                  __nv_bfloat16* output, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) output[index] = table[input[index]];
}

extern "C" int ir_camera_convert(const unsigned char* input, const __nv_bfloat16* table,
                                 __nv_bfloat16* output, int count, cudaStream_t stream) {
    normalize_cameras<<<(count + 255) / 256, 256, 0, stream>>>(input, table, output, count);
    return cudaGetLastError();
}

extern "C" int ir_delete(RoutedGraph* state) {
    auto rc = state->exec ? cudaGraphExecDestroy(state->exec) : cudaSuccess;
    auto graph_rc = cudaGraphDestroy(state->graph);
    delete state;
    return rc != cudaSuccess ? rc : graph_rc;
}
