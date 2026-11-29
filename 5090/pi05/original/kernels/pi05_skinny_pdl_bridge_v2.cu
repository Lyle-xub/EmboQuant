#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <vector>

// Same BF16 boundary as FlashRT gate_geglu_merged. Both arms call this
// producer. The CUDA Graph edge to skinny determines whether it can overlap.
__global__ void pi05_pdl_geglu(const __nv_bfloat16* merged, __nv_bfloat16* out,
                              int rows, int hidden) {
    if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * hidden) {
        const int base = 2 * hidden * (i / hidden) + i % hidden;
        const float g = __bfloat162float(merged[base]);
        const float u = __bfloat162float(merged[base + hidden]);
        const float gelu = g / (1.0f + expf(-1.5957691216057308f * g * (1.0f + 0.044715f * g * g)));
        out[i] = __float2bfloat16_rn(gelu * u);
    }
}

extern "C" int pi05_launch_gate(const __nv_bfloat16* merged, __nv_bfloat16* out,
                                int rows, int hidden, cudaStream_t stream) {
    pi05_pdl_geglu<<<(rows * hidden + 255) / 256, 256, 0, stream>>>(merged, out, rows, hidden);
    return cudaGetLastError();
}

extern "C" int pi05_pdl_edges(cudaGraph_t graph, int* result) {
    size_t n = 0;
    auto err = cudaGraphGetEdges_v2(graph, nullptr, nullptr, nullptr, &n);
    if (err != cudaSuccess) return err;
    std::vector<cudaGraphNode_t> from(n), to(n);
    std::vector<cudaGraphEdgeData> data(n);
    err = cudaGraphGetEdges_v2(graph, from.data(), to.data(), data.data(), &n);
    if (err != cudaSuccess) return err;
    for (int i = 0; i < 5; ++i) result[i] = 0;
    for (size_t i = 0; i < n; ++i) {
        const bool programmatic = data[i].type == cudaGraphDependencyTypeProgrammatic;
        if (programmatic) ++result[0];
        cudaGraphNodeType type;
        err = cudaGraphNodeGetType(from[i], &type);
        if (err != cudaSuccess) return err;
        if (type != cudaGraphNodeTypeKernel) continue;
        cudaKernelNodeParams params{};
        err = cudaGraphKernelNodeGetParams(from[i], &params);
        // The full D2 Graph also contains Driver-loaded Humming CUBINs.
        // Those nodes have typed edge metadata but no runtime host function.
        if (err == cudaErrorInvalidDeviceFunction) {
            ++result[4];
            cudaGetLastError();
            continue;
        }
        if (err != cudaSuccess) return err;
        if (params.func == reinterpret_cast<void*>(pi05_pdl_geglu)) {
            ++result[1];
            if (programmatic) ++result[2];
            if (programmatic && data[i].from_port == cudaGraphKernelNodePortProgrammatic) ++result[3];
        }
    }
    return cudaSuccess;
}

extern "C" int pi05_event_new(cudaEvent_t* out) { return cudaEventCreate(out); }
extern "C" int pi05_event_mark(cudaEvent_t event, cudaStream_t stream) {
    return cudaEventRecordWithFlags(event, stream, cudaEventRecordExternal);
}
extern "C" int pi05_event_ms(float* out, cudaEvent_t start, cudaEvent_t end) {
    return cudaEventElapsedTime(out, start, end);
}
