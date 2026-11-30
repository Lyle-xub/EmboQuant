#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "cute/tensor.hpp"

namespace thor_dense {
using namespace cute;
using E8=cutlass::float_e4m3_t;
using E16=cutlass::half_t;
using Row=cutlass::layout::RowMajor;
using Col=cutlass::layout::ColumnMajor;
using Arch=cutlass::arch::Sm100;
using Op=cutlass::arch::OpClassTensorOp;
using Cluster=Shape<_2,_1,_1>;

template<class Tile,class LayoutD>
struct Kernel {
  using Epilogue=typename cutlass::epilogue::collective::CollectiveBuilder<
      Arch,Op,Tile,Cluster,cutlass::epilogue::collective::EpilogueTileAuto,
      float,float,void,LayoutD,8,E16,LayoutD,8,
      cutlass::epilogue::TmaWarpSpecialized2Sm>::CollectiveOp;
  using Mainloop=typename cutlass::gemm::collective::CollectiveBuilder<
      Arch,Op,E8,Row,16,E8,Col,16,float,Tile,Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epilogue::SharedStorage)>,
      cutlass::gemm::KernelTmaWarpSpecialized2SmSm100>::CollectiveOp;
  using Impl=cutlass::gemm::kernel::GemmUniversal<Shape<int,int,int,int>,Mainloop,Epilogue,void>;
  using Gemm=cutlass::gemm::device::GemmUniversalAdapter<Impl>;

  static int run(const void* a, const void* b, void* d, int m, int n, int k, float alpha,
                 const float* alpha_device, void* workspace, size_t bytes, cudaStream_t s) {
    auto sa=cutlass::make_cute_packed_stride(typename Impl::StrideA{}, {m,k,1});
    auto sb=cutlass::make_cute_packed_stride(typename Impl::StrideB{}, {n,k,1});
    auto sd=cutlass::make_cute_packed_stride(typename Impl::StrideD{}, {m,n,1});
    typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm, {m,n,k,1},
      {static_cast<const E8*>(a),sa,static_cast<const E8*>(b),sb},
      {{alpha,0.0f},nullptr,sd,static_cast<E16*>(d),sd}};
    args.epilogue.thread.alpha_ptr=alpha_device;
    Gemm gemm;
    auto rc=gemm.can_implement(args);
    if (rc!=cutlass::Status::kSuccess) return 0x10000+int(rc);
    const auto required=Gemm::get_workspace_size(args);
    if (required>bytes) return 0x40000;
    rc=gemm.initialize(args,required ? workspace : nullptr,s);
    if (rc!=cutlass::Status::kSuccess) return 0x20000+int(rc);
    rc=gemm.run(s);
    return rc==cutlass::Status::kSuccess ? 0 : 0x30000+int(rc);
  }
};

__global__ void vision_epilogue(const half* in,half* output,const half* bias,int count,int width,int op) {
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=blockDim.x*gridDim.x) {
    float q=__half2float(in[i])+__half2float(bias[i%width]);
    if(op==1) {
      const float z=0.7978845608028654f*q*(1.f+0.044715f*q*q);
      q=0.5f*q*(1.f+tanhf(z));
    } else if(op==2) {
      q+=__half2float(output[i]);
    }
    output[i]=__float2half_rn(q);
  }
}

} // namespace thor_dense

extern "C" int thor_2sm_gemm(const void* a,const void* b,void* d,int m,int n,int k,
                             float alpha,const float* alpha_device,void* ws,size_t bytes,
                             int variant,cudaStream_t stream) {
  using namespace thor_dense;
  if(variant==0)
    return Kernel<Shape<_256,_128,_128>,thor_dense::Row>::run(a,b,d,m,n,k,alpha,alpha_device,ws,bytes,stream);
  if(variant==1)
    return Kernel<Shape<_256,_64,_128>,thor_dense::Col>::run(b,a,d,n,m,k,alpha,alpha_device,ws,bytes,stream);
  if(variant==2)
    return Kernel<Shape<_256,_128,_64>,thor_dense::Col>::run(b,a,d,n,m,k,alpha,alpha_device,ws,bytes,stream);
  return cudaErrorInvalidValue;
}

extern "C" int thor_2sm_vision_epilogue(const half* in,half* out,const half* bias,
                                        int m,int n,int op,cudaStream_t stream) {
  if (!in || !out || !bias || m<=0 || n<=0 || op<0 || op>2) return cudaErrorInvalidValue;
  const int nblocks=(m*n+255)/256;
  thor_dense::vision_epilogue<<<nblocks<320 ? nblocks:320,256,0,stream>>>(in,out,bias,m*n,n,op);
  return cudaPeekAtLastError();
}
