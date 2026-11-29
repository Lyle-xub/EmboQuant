#include <cuda_runtime.h>
// CUDA 13 added edge annotations to these graph APIs. The archived CUDA 12.8
// callers use default dependency edges and do not consume edge annotations.
#if CUDART_VERSION >= 13000
#define cudaStreamGetCaptureInfo(stream, status, id, graph, deps, count) \
    cudaStreamGetCaptureInfo(stream, status, id, graph, deps, nullptr, count)
#define cudaGraphAddNode(node, graph, deps, count, params) \
    cudaGraphAddNode(node, graph, deps, nullptr, count, params)
#endif
#include "qg128_port_graph.cu"
