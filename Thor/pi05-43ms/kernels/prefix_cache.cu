#include "capture_if.cuh"

__global__ void pi_prefix_cache_tag(int* tag,int bits,cudaGraphConditionalHandle handle) {
    const bool refresh=*tag!=bits;
    *tag=bits;
    cudaGraphSetConditional(handle,refresh);
}
extern "C" int pi_prefix_miss(cudaStream_t s,int* tag,int bits,cudaGraph_t* parent,cudaGraphNode_t* join,cudaGraph_t* child) {
    cudaGraphConditionalHandle h{};
    void* args[]={&tag,&bits,&h};
    return capture_if(s,reinterpret_cast<void*>(pi_prefix_cache_tag),args,&h,parent,join,child);
}
extern "C" int pi_prefix_join(cudaStream_t s,cudaGraph_t parent,cudaGraphNode_t join,cudaGraph_t child) {
    cudaGraph_t actual{};
    auto rc=cudaStreamEndCapture(s,&actual);
    if(rc!=cudaSuccess || actual!=child) return rc!=cudaSuccess?rc:cudaErrorInvalidValue;
    return cudaStreamBeginCaptureToGraph(s,parent,&join,nullptr,1,cudaStreamCaptureModeRelaxed);
}
