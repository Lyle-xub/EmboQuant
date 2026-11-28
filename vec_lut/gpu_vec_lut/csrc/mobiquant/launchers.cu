#include <ATen/core/Tensor.h>
#include <ATen/Functions.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <optional>
#define AMV_G 2
#define amv_direct amv_direct_g2
#define amv_direct_tiled amv_direct_tiled_g2
#define amv_global_build amv_global_build_g2
#define amv_global_lookup amv_global_lookup_g2
#define amv_fused amv_fused_g2
#define amv_qgroup amv_qgroup_g2
#define AMV_QWARPS 8
#define AMV_QMT 128
#define AMV_QUNROLL 4
#include "direct_slice.cu"
#include "global_lut.cu"
#include "fused_amv_lut.cu"
#include "qgroup_v06.cu"
#undef AMV_G
#undef amv_direct
#undef amv_direct_tiled
#undef amv_global_build
#undef amv_global_lookup
#undef amv_fused
#undef amv_qgroup
#define AMV_G 4
#define amv_direct amv_direct_g4
#define amv_direct_tiled amv_direct_tiled_g4
#define amv_global_build amv_global_build_g4
#define amv_global_lookup amv_global_lookup_g4
#define amv_fused amv_fused_g4
#define amv_qgroup amv_qgroup_g4
#include "direct_slice.cu"
#include "global_lut.cu"
#include "fused_amv_lut.cu"
#include "qgroup_v06.cu"
// Frozen large-N Round 3 native configuration; old entry points stay intact.
#undef AMV_G
#undef AMV_QMT
#undef AMV_META_LAYOUT
#undef amv_qgroup
#undef amv_direct
#undef amv_direct_tiled
#define AMV_META_LAYOUT 1
#define AMV_CODE_BATCH 2
#define AMV_SPLIT_K int(gridDim.z)
#define AMV_G 2
#define AMV_QMT 128
#define amv_qgroup amv_qgroup_fast_g2
#define amv_direct amv_direct_meta_g2
#define amv_direct_tiled amv_direct_tiled_meta_g2
#include "qgroup_v07.cu"
#include "direct_slice.cu"
#undef AMV_G
#undef AMV_QMT
#undef amv_qgroup
#undef amv_direct
#undef amv_direct_tiled
#define AMV_G 4
#define AMV_QMT 256
#define amv_qgroup amv_qgroup_fast_g4
#define amv_direct amv_direct_meta_g4
#define amv_direct_tiled amv_direct_tiled_meta_g4
#include "qgroup_v07.cu"
#include "direct_slice.cu"
// Round 4: full table, one packed group resident, two independent warps.
#undef AMV_G
#undef AMV_QWARPS
#undef AMV_QMT
#undef AMV_CHANNEL_LAYOUT
#undef amv_qgroup
#define AMV_G 2
#define AMV_QWARPS 2
#define AMV_QMT 256
#define AMV_CHANNEL_LAYOUT 2
#define AMV_LUT_TILE 1
#define amv_qgroup amv_qgroup_full_g2
#include "full_amv_lut.cu"
#undef AMV_G
#undef amv_qgroup
#define AMV_G 4
#define amv_qgroup amv_qgroup_full_g4
#include "full_amv_lut.cu"
using T=at::Tensor;
using O=std::optional<T>;
void amv_launch(T xt,T p,T s,T a,O bias,O mask,T y,int g,int qg,int fixed,int impl,bool legacy_empty_splits) {
 int N=xt.size(1),K=xt.size(0),M=p.size(2),E=p.size(0);
 auto stream=c10::cuda::getCurrentCUDAStream();
 const float* X=xt.data_ptr<float>();const unsigned char* P=p.data_ptr<unsigned char>();
 const float *S=s.data_ptr<float>(),*A=a.data_ptr<float>(),*Bias=bias?bias->data_ptr<float>():nullptr;
 const unsigned char* Mask=mask?reinterpret_cast<const unsigned char*>(mask->data_ptr<bool>()):nullptr;
 float* Y=y.data_ptr<float>();
 cudaDeviceProp prop;C10_CUDA_CHECK(cudaGetDeviceProperties(&prop,xt.get_device()));
 int shared=impl==7?2*(1<<(2*g))*4:(impl==1||impl==6)?4*qg*4:((impl==4||impl==5)?8*(128/g)*(g==4?32:16)*4:(1<<(2*g))*32*4);
 if(impl==1 || impl==3 || impl>=4) TORCH_CHECK(shared<=prop.sharedMemPerBlock,"Shared memory exceeds default device limit");
 T table,partials;
 int splits=legacy_empty_splits?8:std::min(8,(K+qg-1)/qg);
 if(impl==5 || impl==7)partials=at::empty({splits,N,M},xt.options());
 if(impl==2) {
   int64_t count=int64_t(p.size(1))*(1<<(2*g))*N;
   TORCH_CHECK(count*4<=256*1024*1024,"Global LUT exceeds 256 MiB cap");
   table=at::empty({count},xt.options());
 }
 #define LAUNCH(G) \
 if(impl==0)amv_direct_g##G<<<(N*M+127)/128,128,0,stream>>>(X,P,S,A,Bias,Mask,Y,N,M,K,E,qg,fixed); \
 else if(impl==1)amv_direct_tiled_g##G<<<dim3((M+31)/32,(N+3)/4),128,shared,stream>>>(X,P,S,A,Bias,Mask,Y,N,M,K,E,qg,fixed); \
 else if(impl==2) { \
   amv_global_build_g##G<<<(table.numel()+255)/256,256,0,stream>>>(X,table.data_ptr<float>(),N,K); \
   amv_global_lookup_g##G<<<(N*M+127)/128,128,0,stream>>>(X,P,S,A,Bias,Mask,Y,table.data_ptr<float>(),N,M,K,E,qg,fixed); \
 } else if(impl==4) amv_qgroup_g##G<<<dim3((M+127)/128,(N+7)/8),256,shared,stream>>>(X,P,S,A,Bias,Mask,Y,nullptr,N,M,K,E,qg,fixed); \
 else if(impl==5) { \
   amv_qgroup_fast_g##G<<<dim3((M+(G==2?128:256)-1)/(G==2?128:256),(N+7)/8,splits),256,shared,stream>>>(X,P,S,A,Bias,Mask,partials.data_ptr<float>(),nullptr,N,M,K,E,qg,fixed); \
   amv_reduce_partials<<<(N*M+255)/256,256,0,stream>>>(partials.data_ptr<float>(),Y,N*M,splits); \
 } else if(impl==7) { \
   amv_qgroup_full_g##G<<<dim3((M+255)/256,(N+1)/2,splits),64,shared,stream>>>(X,P,S,A,Bias,Mask,partials.data_ptr<float>(),nullptr,N,M,K,E,qg,fixed); \
   amv_reduce_partials<<<(N*M+255)/256,256,0,stream>>>(partials.data_ptr<float>(),Y,N*M,splits); \
 } else if(impl==6)amv_direct_tiled_meta_g##G<<<dim3((M+31)/32,(N+3)/4),128,shared,stream>>>(X,P,S,A,Bias,Mask,Y,N,M,K,E,qg,fixed); \
 else amv_fused_g##G<<<dim3((M+3)/4,(N+31)/32),128,shared,stream>>>(X,P,S,A,Bias,Mask,Y,nullptr,N,M,K,E,qg,fixed);
 if(g==2) {LAUNCH(2)} else {LAUNCH(4)}
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
