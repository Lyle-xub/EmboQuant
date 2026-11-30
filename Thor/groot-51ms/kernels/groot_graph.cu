#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <vector>

struct GraphState {
  cudaGraph_t graph{};
  cudaGraphExec_t executable{};
  cudaStream_t stream{};
  std::vector<cudaGraphNode_t> tail;
};

// The archived 5090 live scorer uses 128 uniformly spaced BF16 samples,
// eight ordered sums of squares and the original FP32 MLP/tie ordering.
__global__ void groot_bf16_router(const __nv_bfloat16* src, int length,
      const float* weights, const float* scales, const float* biases, int slot,
      int* selected, const int* forced, cudaGraphConditionalHandle conditional) {
  __shared__ float samples[128];
  __shared__ float features[8];
  const int tid = threadIdx.x;
  const int offset = static_cast<unsigned long long>(tid) * length / 128;
  const float x = __bfloat162float(src[offset]);
  samples[tid] = x*x;
  __syncthreads();
  if (tid < 8) {
    float sum = 0.0f;
    for (int j = 0; j < 16; ++j) sum += samples[16*tid+j];
    features[tid] = sum * scales[slot] / 16.0f;
  }
  __syncthreads();
  if (tid != 0) return;
  float hidden[4];
  for (int i = 0; i < 4; ++i) {
    float sum = weights[32+i];
    for (int j = 0; j < 8; ++j) sum = fmaf(weights[8*i+j], features[j], sum);
    hidden[i] = fmaxf(sum, 0.0f);
  }
  float best = -FLT_MAX;
  int picked = 0;
  for (int i = 0; i < 4; ++i) {
    float score = biases[4*slot+i];
    for (int j = 0; j < 4; ++j) score = fmaf(weights[36+4*i+j], hidden[j], score);
    if (score > best) { best = score; picked = i; }
  }
  const int override = forced[slot];
  if (override >= 0 && override < 4) picked = override;
  selected[slot] = 2 * (picked+1);
  cudaGraphSetConditional(conditional, picked);
}

__global__ void groot_branch_receipt(int* executed, int slot, int width) {
  executed[slot] = width;
}

extern "C" int groot_graph_create(GraphState** dst, cudaStream_t stream) {
  auto* state = new GraphState;
  auto status = cudaGraphCreate(&state->graph, 0);
  if (status != cudaSuccess) { delete state; return status; }
  state->stream = stream;
  *dst = state;
  return cudaSuccess;
}

extern "C" int groot_graph_start(GraphState* state) {
  return cudaStreamBeginCaptureToGraph(state->stream, state->graph, state->tail.data(), nullptr,
                                        state->tail.size(), cudaStreamCaptureModeRelaxed);
}

extern "C" int groot_graph_stop(GraphState* state) {
  cudaStreamCaptureStatus active;
  const cudaGraphNode_t* tail = nullptr;
  size_t size = 0;
  auto status = cudaStreamGetCaptureInfo(state->stream, &active, nullptr, nullptr, &tail, nullptr, &size);
  if (status != cudaSuccess) return status;
  if (active != cudaStreamCaptureStatusActive) return cudaErrorStreamCaptureInvalidated;
  if (size) state->tail.assign(tail, tail+size);
  cudaGraph_t captured{};
  return cudaStreamEndCapture(state->stream, &captured);
}

extern "C" int groot_graph_switch(GraphState* state, const __nv_bfloat16* x, int length,
      const float* weights, const float* scales, const float* bias, int slot,
      int* picked, const int* forced, cudaGraph_t* branches) {
  cudaGraphConditionalHandle handle;
  auto status = cudaGraphConditionalHandleCreate(&handle, state->graph);
  if (status != cudaSuccess) return status;
  cudaKernelNodeParams node{};
  void* args[] = {&x, &length, &weights, &scales, &bias, &slot, &picked, &forced, &handle};
  node.func = reinterpret_cast<void*>(groot_bf16_router);
  node.gridDim = dim3(1);
  node.blockDim = dim3(128);
  node.kernelParams = args;
  cudaGraphNode_t scored;
  status = cudaGraphAddKernelNode(&scored, state->graph, state->tail.data(), state->tail.size(), &node);
  if (status != cudaSuccess) return status;
  cudaGraphNodeParams conditional{};
  conditional.type = cudaGraphNodeTypeConditional;
  conditional.conditional.handle = handle;
  conditional.conditional.type = cudaGraphCondTypeSwitch;
  conditional.conditional.size = 4;
  cudaGraphNode_t choice;
  status = cudaGraphAddNode(&choice, state->graph, &scored, nullptr, 1, &conditional);
  if (status != cudaSuccess) return status;
  for (int i = 0; i < 4; ++i) branches[i] = conditional.conditional.phGraph_out[i];
  state->tail.assign(1, choice);
  return cudaSuccess;
}

extern "C" int groot_branch_start(cudaStream_t stream, cudaGraph_t child) {
  return cudaStreamBeginCaptureToGraph(stream, child, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed);
}

extern "C" int groot_branch_end(cudaStream_t stream) {
  cudaGraph_t captured{};
  return cudaStreamEndCapture(stream, &captured);
}

extern "C" int groot_graph_record(int* executed, int slot, int bits, cudaStream_t stream) {
  groot_branch_receipt<<<1, 1, 0, stream>>>(executed, slot, bits);
  return cudaPeekAtLastError();
}

extern "C" int groot_graph_finalize(GraphState* state, size_t* nodes) {
  auto status = cudaGraphGetNodes(state->graph, nullptr, nodes);
  if (status != cudaSuccess) return status;
  return cudaGraphInstantiate(&state->executable, state->graph, 0);
}

extern "C" int groot_graph_replay(GraphState* state, cudaStream_t stream) {
  return cudaGraphLaunch(state->executable, stream);
}

extern "C" int groot_graph_delete(GraphState* state) {
  auto status = cudaGraphExecDestroy(state->executable);
  if (status == cudaSuccess) status = cudaGraphDestroy(state->graph);
  delete state;
  return status;
}

extern "C" const char* groot_cuda_error(int status) {
  return cudaGetErrorString(static_cast<cudaError_t>(status));
}
