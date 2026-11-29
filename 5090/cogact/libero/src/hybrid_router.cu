#include "qg128_port_graph.cu"

namespace {

enum ReuseKind : int { Fresh = 0, Adjacent = 1, CrossQuery = 2 };

__global__ void hybrid_action_route(const __nv_bfloat16* values, int length,
                                    const float* network, const float* scales, const float* bias,
                                    int slot, int step, int* desired, float* diagnostics,
                                    const int* disabled_force, const int* reuse_enabled,
                                    const int* incoming_widths, const int* fresh_widths,
                                    cudaGraphConditionalHandle handle) {
    const int natural = score_width(values, length, network, scales, bias, slot,
                                    diagnostics, disabled_force);
    if (natural < 0) return;
    const int bits = 2 * (natural + 1);
    desired[slot] = bits;
    int branch = natural;
    if (*reuse_enabled) {
        if (incoming_widths[step] == bits) {
            branch = 5;
        } else if (step > 0 && fresh_widths[step - 1] == bits) {
            branch = 4;
        }
    }
    cudaGraphSetConditional(handle, branch);
}

__global__ void hybrid_action_store_receipt(const int* desired, int* executed, int* fresh,
                                             int* kinds, int slot, int step, int bits,
                                             int kind) {
    executed[slot] = kind == Fresh ? bits : desired[slot];
    fresh[step] = kind == Fresh ? bits : -1;
    kinds[step] = kind;
}

}  // namespace

extern "C" int ir_hybrid_action(RoutedGraph* state, const __nv_bfloat16* values, int length,
                                 const float* network, const float* scales, const float* bias,
                                 int slot, int step, int* desired, float* features,
                                 const int* disabled_force, const int* reuse_enabled,
                                 const int* incoming_widths, const int* fresh_widths,
                                 cudaGraph_t* bodies) {
    cudaGraphConditionalHandle handle{};
    auto rc = cudaGraphConditionalHandleCreate(&handle, state->graph);
    if (rc != cudaSuccess) return rc;
    void* arguments[] = {&values, &length, &network, &scales, &bias, &slot, &step,
                         &desired, &features, &disabled_force, &reuse_enabled,
                         &incoming_widths, &fresh_widths, &handle};
    cudaKernelNodeParams scorer{};
    scorer.func = reinterpret_cast<void*>(hybrid_action_route);
    scorer.gridDim = dim3(1);
    scorer.blockDim = dim3(128);
    scorer.kernelParams = arguments;
    cudaGraphNode_t select{}, dispatch{};
    rc = cudaGraphAddKernelNode(&select, state->graph, state->tail.data(), state->tail.size(), &scorer);
    if (rc != cudaSuccess) return rc;
    rc = conditional(state->graph, &select, 1, handle, cudaGraphCondTypeSwitch, 6, &dispatch, bodies);
    if (rc == cudaSuccess) state->tail.assign(1, dispatch);
    return rc;
}

extern "C" int ir_hybrid_receipt(const int* desired, int* executed, int* fresh, int* kinds,
                                  int slot, int step, int bits, int kind, cudaStream_t stream) {
    hybrid_action_store_receipt<<<1, 1, 0, stream>>>(desired, executed, fresh, kinds, slot, step, bits, kind);
    return cudaGetLastError();
}
