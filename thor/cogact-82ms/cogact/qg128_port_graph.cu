#include "router.cu"

extern "C" int ir_replay_children(RoutedGraph* state,cudaStream_t stream) {
    return cudaGraphLaunch(state->exec,stream);
}

namespace {
// Preserve the original sample locations, FP32 sum order and tie breaking.
#ifdef QG128_ROUTER_PARALLEL
constexpr int score_threads=32;

__device__ int score_width(const __nv_bfloat16* values,int length,const float* network,
                           const float* scales,const float* bias,int slot,
                           float* diagnostics,const int* forced) {
    __shared__ float samples[128];
    __shared__ float features[8];
    __shared__ float hidden[4];
    const int lane=threadIdx.x;
    #pragma unroll
    for(int i=lane;i<128;i+=32) {
        const auto at=static_cast<unsigned long long>(i)*length/128;
        const float x=__bfloat162float(values[at]);
        samples[i]=x*x;
    }
    __syncwarp();
    if(lane<8) {
        float sum=0.f;
        for(int j=0;j<16;++j) sum+=samples[16*lane+j];
        features[lane]=sum*scales[slot]/16.f;
        if(diagnostics) diagnostics[8*slot+lane]=features[lane];
    }
    __syncwarp();
    if(lane<4) {
        float acc=network[32+lane];
        for(int f=0;f<8;++f) acc=fmaf(network[8*lane+f],features[f],acc);
        hidden[lane]=fmaxf(acc,0.f);
    }
    __syncwarp();
    float own=-FLT_MAX;
    if(lane<4) {
        own=bias[4*slot+lane];
        for(int h=0;h<4;++h) own=fmaf(network[36+4*lane+h],hidden[h],own);
    }
    int plan=0;
    float best=-FLT_MAX;
    #pragma unroll
    for(int i=0;i<4;++i) {
        const float logit=__shfl_sync(0xffffffff,own,i);
        if(logit>best) {best=logit; plan=i;}
    }
    if(lane!=0) return -1;
    return *forced>=0 ? *forced : plan;
}
#else
constexpr int score_threads=128;
__device__ int score_width(const __nv_bfloat16* values, int length, const float* network,
                           const float* scales, const float* bias, int slot,
                           float* diagnostics, const int* forced) {
    __shared__ float samples[128];
    __shared__ float features[8];
    const int t=threadIdx.x;
    const int at=static_cast<unsigned long long>(t)*length/128;
    const float x=__bfloat162float(values[at]);
    samples[t]=x*x;
    __syncthreads();
    if(t<8) {
        float sum=0.f;
        for(int j=0;j<16;++j) sum+=samples[16*t+j];
        features[t]=sum*scales[slot]/16.f;
        if(diagnostics) diagnostics[8*slot+t]=features[t];
    }
    __syncthreads();
    if(t!=0) return -1;
    float hidden[4];
    for(int h=0;h<4;++h) {
        float acc=network[32+h];
        for(int f=0;f<8;++f) acc=fmaf(network[8*h+f],features[f],acc);
        hidden[h]=fmaxf(acc,0.f);
    }
    int plan=0;
    float best=-FLT_MAX;
    for(int k=0;k<4;++k) {
        float logit=bias[4*slot+k];
        for(int h=0;h<4;++h) logit=fmaf(network[36+4*k+h],hidden[h],logit);
        if(logit>best) { best=logit; plan=k; }
    }
    return *forced>=0 ? *forced : plan;
}
#endif

__global__ void route_default_or_alternate(const __nv_bfloat16* values, int length,
                                           const float* network, const float* scales,
                                           const float* bias, int slot, int* desired,
                                           float* diagnostics, const int* forced, int preferred,
                                           cudaGraphConditionalHandle common,
                                           cudaGraphConditionalHandle alternate) {
    const int plan=score_width(values,length,network,scales,bias,slot,diagnostics,forced);
    if(plan<0) return;
    desired[slot]=2*(plan+1);
    cudaGraphSetConditional(common,plan==preferred);
    if(plan!=preferred) cudaGraphSetConditional(alternate,plan-(plan>preferred));
}

__global__ void route_device_tail(const __nv_bfloat16* values, int length,
                                  const float* network, const float* scales,
                                  const float* bias, int slot, int* desired,
                                  float* diagnostics, const int* forced,
                                  const cudaGraphExec_t* ordering, int* launch_status) {
    const int plan=score_width(values,length,network,scales,bias,slot,diagnostics,forced);
    if(plan<0) return;
    desired[slot]=2*(plan+1);
    const auto rc=cudaGraphLaunch(ordering[plan],cudaStreamGraphTailLaunch);
    if(rc!=cudaSuccess) atomicCAS(launch_status,0,int(rc));
}

__global__ void route_transcode_depth(const __nv_bfloat16* values,int length,const float* network,
                                      const float* scales,const float* bias,int slot,int* desired,
                                      float* diagnostics,const int* forced) {
    const int plan=score_width(values,length,network,scales,bias,slot,diagnostics,forced);
    if(plan>=0) desired[slot]=2*(plan+1);
}

__global__ void qg128_prefix_stamp(unsigned long long* clock) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    *clock=t;
}

cudaError_t conditional(cudaGraph_t graph, const cudaGraphNode_t* deps, size_t count,
                        cudaGraphConditionalHandle handle, cudaGraphConditionalNodeType type,
                        unsigned size, cudaGraphNode_t* node, cudaGraph_t* bodies) {
    cudaGraphNodeParams opts{};
    opts.type=cudaGraphNodeTypeConditional;
    opts.conditional.handle=handle;
    opts.conditional.type=type;
    opts.conditional.size=size;
    auto rc=cudaGraphAddNode(node,graph,deps,count,&opts);
    if(rc!=cudaSuccess) return rc;
    for(unsigned i=0;i<size;++i) bodies[i]=opts.conditional.phGraph_out[i];
    return cudaSuccess;
}
}

extern "C" int ir_default_or_alternate(RoutedGraph* state, const __nv_bfloat16* values, int length,
                                       const float* network, const float* scales, const float* bias,
                                       int slot, int* desired, float* features, const int* forced,
                                       int preferred, cudaGraph_t* bodies) {
    if(preferred<0 || preferred>3) return cudaErrorInvalidValue;
    cudaGraphConditionalHandle common{},alternate{};
    auto rc=cudaGraphConditionalHandleCreate(&common,state->graph);
    if(rc!=cudaSuccess) return rc;
    rc=cudaGraphConditionalHandleCreate(&alternate,state->graph);
    if(rc!=cudaSuccess) return rc;
    void* args[]={&values,&length,&network,&scales,&bias,&slot,&desired,&features,&forced,
                  &preferred,&common,&alternate};
    cudaKernelNodeParams scorer{};
    scorer.func=reinterpret_cast<void*>(route_default_or_alternate);
    scorer.gridDim=dim3(1);
    scorer.blockDim=dim3(score_threads);
    scorer.kernelParams=args;
    cudaGraphNode_t score{},dispatch{},otherwise{};
    rc=cudaGraphAddKernelNode(&score,state->graph,state->tail.data(),state->tail.size(),&scorer);
    if(rc!=cudaSuccess) return rc;
    cudaGraph_t on_match[2];
    rc=conditional(state->graph,&score,1,common,cudaGraphCondTypeIf,2,&dispatch,on_match);
    if(rc!=cudaSuccess) return rc;
    cudaGraph_t off_table[3];
    rc=conditional(on_match[1],nullptr,0,alternate,cudaGraphCondTypeSwitch,3,&otherwise,off_table);
    if(rc!=cudaSuccess) return rc;
    for(int i=0;i<4;++i) bodies[i]=i==preferred ? on_match[0] : off_table[i-(i>preferred)];
    state->tail.assign(1,dispatch);
    return cudaSuccess;
}

extern "C" int ir_device_tail(RoutedGraph* state, const __nv_bfloat16* values, int length,
                             const float* network, const float* scales, const float* bias,
                             int slot, int* desired, float* features, const int* forced,
                             const cudaGraphExec_t* ordering, int* launch_status) {
    void* args[]={&values,&length,&network,&scales,&bias,&slot,&desired,&features,&forced,&ordering,&launch_status};
    cudaKernelNodeParams scorer{};
    scorer.func=reinterpret_cast<void*>(route_device_tail);
    scorer.gridDim=dim3(1);
    scorer.blockDim=dim3(score_threads);
    scorer.kernelParams=args;
    cudaGraphNode_t score{};
    return cudaGraphAddKernelNode(&score,state->graph,state->tail.data(),state->tail.size(),&scorer);
}

extern "C" int ir_device_upload(RoutedGraph* state,cudaGraphExec_t* exec,size_t* nodes) {
    auto rc=cudaGraphGetNodes(state->graph,nullptr,nodes);
    if(rc!=cudaSuccess) return rc;
    rc=cudaGraphInstantiateWithFlags(&state->exec,state->graph,cudaGraphInstantiateFlagDeviceLaunch);
    if(rc!=cudaSuccess) return rc;
    rc=cudaGraphUpload(state->exec,state->stream);
    if(rc==cudaSuccess) *exec=state->exec;
    return rc;
}

extern "C" int ir_device_append(RoutedGraph* branch,const RoutedGraph* continuation) {
    cudaGraphNode_t tail{};
    return cudaGraphAddChildGraphNode(&tail,branch->graph,branch->tail.data(),branch->tail.size(),
                                      continuation->graph);
}

extern "C" int ir_score_depth(const __nv_bfloat16* values,int length,const float* network,
                              const float* scales,const float* bias,int slot,int* desired,
                              float* diagnostics,const int* forced,cudaStream_t stream) {
    route_transcode_depth<<<1,score_threads,0,stream>>>(values,length,network,scales,bias,slot,desired,diagnostics,forced);
    return cudaGetLastError();
}

extern "C" int ir_stamp_prefix(unsigned long long* clock,cudaStream_t stream) {
    qg128_prefix_stamp<<<1,1,0,stream>>>(clock);
    return cudaGetLastError();
}
