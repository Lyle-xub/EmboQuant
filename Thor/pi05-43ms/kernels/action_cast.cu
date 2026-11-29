#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

__global__ void decode_action_fp8(const __nv_fp8_e4m3* a,__nv_bfloat16* b,float scale,int size){
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<size) b[i]=__float2bfloat16_rn(float(a[i])*scale);
}
__global__ void export_action_half(const __nv_bfloat16* a,half* b,int size){
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<size) b[i]=__float2half_rn(__bfloat162float(a[i]));
}
extern "C" int thor_action_a8_to_bf16(const void* a,void* b,float scale,int size,cudaStream_t s){
  decode_action_fp8<<<(size+255)/256,256,0,s>>>(static_cast<const __nv_fp8_e4m3*>(a),static_cast<__nv_bfloat16*>(b),scale,size);
  return cudaPeekAtLastError();
}
extern "C" int thor_action_bf16_to_half(const void* a,void* b,int size,cudaStream_t s){
  export_action_half<<<(size+255)/256,256,0,s>>>(static_cast<const __nv_bfloat16*>(a),static_cast<half*>(b),size);
  return cudaPeekAtLastError();
}
