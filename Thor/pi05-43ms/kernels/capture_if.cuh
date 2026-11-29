#pragma once
#include <cuda_runtime.h>
#include <vector>
static int capture_if(cudaStream_t stream,void* function,void** args,cudaGraphConditionalHandle* handle,
                      cudaGraph_t* parent,cudaGraphNode_t* join,cudaGraph_t* child) {
    cudaStreamCaptureStatus mode;
    size_t n=0;
    const cudaGraphNode_t* deps=nullptr;
    auto rc=cudaStreamGetCaptureInfo(stream,&mode,nullptr,parent,&deps,nullptr,&n);
    if (rc!=cudaSuccess) return rc;
    if (mode!=cudaStreamCaptureStatusActive || !*parent) return cudaErrorStreamCaptureInvalidated;
    std::vector<cudaGraphNode_t> tail;
    if (n) tail.assign(deps,deps+n);
    cudaGraph_t ended;
    if ((rc=cudaStreamEndCapture(stream,&ended))!=cudaSuccess) return rc;
    if (ended!=*parent) return cudaErrorInvalidValue;
    if ((rc=cudaGraphConditionalHandleCreate(handle,*parent))!=cudaSuccess) return rc;
    cudaGraphNode_t predicate;
    cudaKernelNodeParams kernel{};
    kernel.func=function;
    kernel.gridDim=dim3(1); kernel.blockDim=dim3(1); kernel.kernelParams=args;
    if ((rc=cudaGraphAddKernelNode(&predicate,*parent,tail.data(),tail.size(),&kernel))!=cudaSuccess) return rc;
    cudaGraphNodeParams cond{};
    cond.type=cudaGraphNodeTypeConditional;
    cond.conditional.handle=*handle;
    cond.conditional.type=cudaGraphCondTypeIf;
    cond.conditional.size=1;
    if ((rc=cudaGraphAddNode(join,*parent,&predicate,nullptr,1,&cond))!=cudaSuccess) return rc;
    *child=cond.conditional.phGraph_out[0];
    return cudaStreamBeginCaptureToGraph(stream,*child,nullptr,nullptr,0,cudaStreamCaptureModeRelaxed);
}
