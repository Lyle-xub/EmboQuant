#define FLASHRT_SKINNY_LANE_ONLY
#include "skinny_slice_a16_sm120.cu"
#include <type_traits>
#include "action_io.cuh"

namespace action_register {
using flash_rt::skinny_a16::Lane;
using flash_rt::skinny_a16::bf;
using flash_rt::skinny_a16::mma;
using flash_rt::nvfp4_skinny::cp_async_16;
constexpr int M=10;

__global__ void interleave_words(const uint2* old,uint2* out,int n,int groups) {
    const size_t span=size_t(n/8)*groups*32;
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=4*span) return;
    const int lane=i%32;
    const size_t cell=(i%span)/32;
    const int col=int(cell/groups)*8+lane/4;
    const int raw=col/2+(col%2)*(n/2);
    const size_t src=(size_t(raw/8)*groups+cell%groups)*32+(raw%8)*4+lane%4;
    out[i]=old[(i/span)*span+src];
}

__device__ __forceinline__ unsigned load_pair(const bf* x,int row,int k,int offset) {
    return row<M?__ldg(reinterpret_cast<const unsigned*>(x+row*k+offset)):0u;
}

__device__ __forceinline__ bf geglu(float g,float u) {
    const float a=__bfloat162float(__float2bfloat16_rn(g));
    const float b=__bfloat162float(__float2bfloat16_rn(u));
    return __float2bfloat16_rn((a/(1.f+expf(-1.5957691216057308f*a*(1.f+.044715f*a*a))))*b);
}

template<int D,int W,int Tiles,bool Fuse,bool Early,bool InputFp8,bool OutputFp16>
__global__ void thor_action_register_gemm(const bf* x,const uint2* packed,const bf* scales,const bf* centers,
                                          void* y,float* scratch,int* blocks,int n,int k,float scale_a) {
    constexpr int BN=W*Tiles*8;
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    const int row=lane/4,q=lane%4;
    const int groups=k/128;
    const int split=blockIdx.y,parts=gridDim.y;
    const int first=groups*split/parts,last=groups*(split+1)/parts;
#ifndef THOR_ACTION_GROUPED
    const size_t span=size_t(n/8)*groups*32;
#endif
    const int base_tile=blockIdx.x*(BN/8)+warp*Tiles;
    float sum[Tiles][4]{};
#ifdef THOR_ACTION_GROUPED
    constexpr int Slots=Tiles<=2?2:1;
#else
    constexpr int Slots=1;
#endif
    Lane<D> codes[Slots][Tiles];
    bf s[Slots][Tiles],z[Slots][Tiles];

    auto load=[&](auto index,int group) {
        constexpr int slot=decltype(index)::value;
        #pragma unroll
        for (int tile=0;tile<Tiles;++tile) {
            const size_t id=size_t(base_tile+tile)*groups+group;
#ifdef THOR_ACTION_GROUPED
            codes[slot][tile].load(packed+id*128+lane,32);
            const unsigned q=__ldg(reinterpret_cast<const unsigned*>(scales)+id*8+row);
            s[slot][tile]=__ushort_as_bfloat16(q);
            z[slot][tile]=__ushort_as_bfloat16(q>>16);
#else
            codes[slot][tile].load(packed+id*32+lane,span);
            s[slot][tile]=scales[id*8+row];
            z[slot][tile]=centers[id*8+row];
#endif
        }
    };
    using Front=std::integral_constant<int,0>;
    using Back=std::integral_constant<int,1>;
    load(Front{},first);
    if constexpr (Early) {
        asm volatile("griddepcontrol.launch_dependents;" ::);
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#ifdef THOR_ACTION_SHARED_A
    const int chunk=(last-first)*128;
    const int pitch=chunk+8;
    extern __shared__ __align__(16) bf buffered[];
    if constexpr (InputFp8) {
        action_io::stage_e4m3(x, buffered, k, first, chunk, pitch, scale_a, W*32, M);
    } else {
        for (int i=threadIdx.x;i<16*(chunk/8);i+=W*32) {
            const int r=i/(chunk/8),d=8*(i%(chunk/8));
            const bool live=r<M;
            const bf* source=live?x+r*k+first*128+d:x;
            cp_async_16(buffered+r*pitch+d,source,live);
        }
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::);
    }
    __syncthreads();
#else
    static_assert(!InputFp8, "E4M3 input requires shared activation staging");
#endif
    auto consume=[&](auto index,int group) {
        constexpr int slot=decltype(index)::value;
        #pragma unroll
        for (int j=0;j<8;++j) {
#ifdef THOR_ACTION_SHARED_A
            const int sm_row=(lane&7)+8*((lane>>3)&1);
            const int sm_col=(group-first)*128+j*16+(lane>>4)*8;
            const auto sm_addr=static_cast<unsigned>(__cvta_generic_to_shared(buffered+sm_row*pitch+sm_col));
            uint32_t a[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                         :"=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]):"r"(sm_addr));
#else
            const int offset=group*128+j*16+2*q;
            uint32_t a[4]={load_pair(x,row,k,offset),load_pair(x,row+8,k,offset),
                           load_pair(x,row,k,offset+8),load_pair(x,row+8,k,offset+8)};
#endif
            #pragma unroll
            for (int tile=0;tile<Tiles;++tile) {
                const unsigned lo=codes[slot][tile].values(j,false,s[slot][tile],z[slot][tile]);
                const unsigned hi=codes[slot][tile].values(j,true,s[slot][tile],z[slot][tile]);
                mma(sum[tile],a,lo,hi);
            }
        }
    };
    if constexpr (Slots==2) {
        for (int group=first;group<last;group+=2) {
            if (group+1<last) load(Back{},group+1);
            consume(Front{},group);
            if (group+1<last) {
                if (group+2<last) load(Front{},group+2);
                consume(Back{},group+1);
            }
        }
    } else {
        for (int group=first;group<last;++group) {
            if (group!=first) load(Front{},group);
            consume(Front{},group);
        }
    }

    #pragma unroll
    for (int tile=0;tile<Tiles;++tile) {
        const int col=(base_tile+tile)*8+2*q;
        #pragma unroll
        for (int h=0;h<2;++h) {
            const int m=row+8*h;
            if (m>=M) continue;
            const auto lo=sum[tile][2*h],hi=sum[tile][2*h+1];
            const int pos=m*n+col;
            if (parts!=1) {
                *reinterpret_cast<float2*>(scratch+size_t(split)*M*n+pos)=make_float2(lo,hi);
            } else if constexpr (Fuse) {
                static_cast<bf*>(y)[pos/2]=geglu(lo,hi);
            } else if constexpr (OutputFp16) {
                action_io::store_fp16(y,pos,lo,hi);
            } else {
                static_cast<__nv_bfloat162*>(y)[pos/2]=__floats2bfloat162_rn(lo,hi);
            }
        }
    }
    if (parts==1) return;
    __shared__ int final;
    __threadfence();
    __syncthreads();
    if (threadIdx.x==0) final=atomicAdd(blocks+blockIdx.x,1)==parts-1;
    __syncthreads();
    if (final) {
        for (int i=threadIdx.x;i<M*BN/2;i+=W*32) {
            const int m=i/(BN/2),col=blockIdx.x*BN+2*(i%(BN/2)),pos=m*n+col;
            float2 a{0,0},b{0,0};
            for (int j=0;j<parts;j+=2) {
                const float* p=scratch+size_t(j)*M*n+pos;
                a.x+=__ldcg(p);
                a.y+=__ldcg(p+1);
                if (j+1<parts) { b.x+=__ldcg(p+M*n); b.y+=__ldcg(p+M*n+1); }
            }
            if constexpr (Fuse) {
                static_cast<bf*>(y)[pos/2]=geglu(a.x+b.x,a.y+b.y);
            } else if constexpr (OutputFp16) {
                action_io::store_fp16(y,pos,a.x+b.x,a.y+b.y);
            } else {
                static_cast<__nv_bfloat162*>(y)[pos/2]=__floats2bfloat162_rn(a.x+b.x,a.y+b.y);
            }
        }
        __syncthreads();
        if (threadIdx.x==0) atomicExch(blocks+blockIdx.x,0);
    }
}

template<int D,int W,int Tiles,bool Fuse,bool InputFp8,bool OutputFp16>
int launch(const bf* x,const uint2* packed,const bf* s,const bf* z,void* y,float* temp,int* counters,
           int n,int k,int split,bool early,float scale_a,cudaStream_t stream) {
    constexpr int BN=8*W*Tiles;
    if (n%BN) return cudaErrorInvalidValue;
    const dim3 grid(n/BN,split);
    int shared=0;
#ifdef THOR_ACTION_SHARED_A
    shared=32*(((k/128+split-1)/split)*128+8);
    static int max_shared=0;
    if (!max_shared) {
        int device=0;
        auto rc=cudaGetDevice(&device);
        if (rc!=cudaSuccess) return rc;
        rc=cudaDeviceGetAttribute(&max_shared,cudaDevAttrMaxSharedMemoryPerBlockOptin,device);
        if (rc!=cudaSuccess) return rc;
        max_shared-=256;
        rc=cudaFuncSetAttribute(thor_action_register_gemm<D,W,Tiles,Fuse,false,InputFp8,OutputFp16>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize,max_shared);
        if (rc!=cudaSuccess) return rc;
        rc=cudaFuncSetAttribute(thor_action_register_gemm<D,W,Tiles,Fuse,true,InputFp8,OutputFp16>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize,max_shared);
        if (rc!=cudaSuccess) return rc;
    }
    if (shared>max_shared) return cudaErrorInvalidValue;
#endif
    if (!early) {
        thor_action_register_gemm<D,W,Tiles,Fuse,false,InputFp8,OutputFp16>
            <<<grid,W*32,shared,stream>>>(x,packed,s,z,y,temp,counters,n,k,scale_a);
        return cudaPeekAtLastError();
    }
    cudaLaunchAttribute attr{};
    attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed=1;
    cudaLaunchConfig_t config{};
    config.gridDim=grid;
    config.blockDim=dim3(W*32);
    config.dynamicSmemBytes=shared;
    config.stream=stream;
    config.attrs=&attr;
    config.numAttrs=1;
    return cudaLaunchKernelEx(&config,thor_action_register_gemm<D,W,Tiles,Fuse,true,InputFp8,OutputFp16>,
                              x,packed,s,z,y,temp,counters,n,k,scale_a);
}

template<int D,bool Fuse,bool InputFp8,bool OutputFp16>
int variant(const bf* x,const uint2* p,const bf* s,const bf* z,void* y,float* tmp,int* ctr,
            int n,int k,int shape,int split,bool early,float scale_a,cudaStream_t stream) {
    #define RUN(W,T) return launch<D,W,T,Fuse,InputFp8,OutputFp16>(x,p,s,z,y,tmp,ctr,n,k,split,early,scale_a,stream)
    switch (shape) {
        case 0: RUN(2,1);
        case 1: RUN(4,1);
        case 2: RUN(4,2);
        case 3: RUN(8,1);
#ifdef THOR_ACTION_GROUPED
        case 4: RUN(2,2);
        case 5: RUN(4,4);
        case 6: RUN(2,4);
#endif
        default: return cudaErrorInvalidValue;
    }
    #undef RUN
}
}

extern "C" int thor_action_interleave(const uint2* x,uint2* y,int n,int k,cudaStream_t stream) {
    if (!x || !y || n<=0 || k<=0 || n%16 || k%128) return cudaErrorInvalidValue;
    const int count=4*(n/8)*(k/128)*32;
    action_register::interleave_words<<<(count+255)/256,256,0,stream>>>(x,y,n,k/128);
    return cudaPeekAtLastError();
}

#ifndef QMQ_ACTION_FP16_OUTPUT
extern "C" int thor_action_register(const __nv_bfloat16* x,const uint2* p,const __nv_bfloat16* s,
                                     const __nv_bfloat16* z,__nv_bfloat16* y,float* tmp,int* counters,
                                     int n,int k,int bits,int shape,int split,int fuse,int early,cudaStream_t stream) {
    using namespace action_register;
    if (!x || !p || !s || !z || !y || n<=0 || k<=0 || k%128 || split<1 || split>k/128
        || (split>1 && (!tmp || !counters))) return cudaErrorInvalidValue;
    #define RUN(D,F) return variant<D,F,false,false>(x,p,s,z,y,tmp,counters,n,k,shape,split,early,1.f,stream)
    #define WIDTH(D) if (fuse) {RUN(D,true);} else {RUN(D,false);}
    switch (bits) {
        case 2: WIDTH(1);
        case 4: WIDTH(2);
        case 6: WIDTH(3);
        case 8: WIDTH(4);
        default: return cudaErrorInvalidValue;
    }
    #undef WIDTH
    #undef RUN
}
#else
extern "C" int thor_action_register_fused(const void* x,const uint2* p,const __nv_bfloat16* s,
    const __nv_bfloat16* z,void* y,float* tmp,int* counters,int n,int k,int bits,int shape,int split,
    int input_fp8,float scale_a,cudaStream_t stream) {
    using namespace action_register;
    if (!x || !p || !s || !z || !y || n<=0 || k<=0 || k%128 || split<1 || split>k/128
        || (split>1 && (!tmp || !counters))) return cudaErrorInvalidValue;
    const auto* input = static_cast<const bf*>(x);
    #define RUN(D,F) return variant<D,false,F,true>(input,p,s,z,y,tmp,counters,n,k,shape,split,false,scale_a,stream)
    #define WIDTH(D) if (input_fp8) { RUN(D,true); } else { RUN(D,false); }
    switch (bits) {
        case 2: WIDTH(1);
        case 4: WIDTH(2);
        case 6: WIDTH(3);
        case 8: WIDTH(4);
        default: return cudaErrorInvalidValue;
    }
    #undef WIDTH
    #undef RUN
}
#endif
