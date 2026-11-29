// SPDX-License-Identifier: Apache-2.0
// Native A16 counterpart to FlashRT's skinny GEMM. Four resident digit planes
// are each reordered into per-MMA-lane 64-bit weight loads; K-chunk dispatch,
// streaming loads, optional split work and the last-CTA epilogue follow the
// skinny family. The float MMA uses the established MoBiQuant BF16 affine grid.
#define FLASHRT_SLICE_ATOMS_ONLY
#include "slice_aware_sm120.cu"
#include "fp4/nvfp4_skinny_common.cuh"
#include <algorithm>

namespace flash_rt::skinny_a16 {
using slice_aware::bf;
using slice_aware::affine;
using slice_aware::word;
using slice_aware::mma;
using nvfp4_skinny::ldg_stream8;
using nvfp4_skinny::cp_async_16;

// One lane owns two K pairs for each of eight m16n8k16 operations. Digits
// belonging to a BF16 pair occupy identical bit positions in two uint16 halves.
__global__ void reorder_plane_words(const uint32_t* src,uint2* out,int n,int k,int ng) {
    int64_t i=static_cast<int64_t>(blockDim.x)*blockIdx.x+threadIdx.x;
    int nt=(n+7)/8,kw=(k+15)/16;
    int64_t plane=static_cast<int64_t>(nt)*ng*32;
    if(i>=4*plane)return;
    int p=i/plane;int64_t cell=i%plane;int lane=cell%32,g=cell/32%ng;
    int oc=(cell/32/ng)*8+lane/4,pair=lane%4*2;uint32_t lo=0,hi=0;
    #pragma unroll
    for(int j=0;j<8;++j){
        int q=g*8+j;
        uint32_t w=oc<n&&q<kw?src[(static_cast<int64_t>(p)*kw+q)*n+oc]:0;
        uint32_t a=w>>(2*pair),b=w>>(16+2*pair);
        lo|=((a&3u)|((a&12u)<<14))<<(2*j);
        hi|=((b&3u)|((b&12u)<<14))<<(2*j);
    }
    out[i]=make_uint2(lo,hi);
}

template<int D>
struct Lane {
    uint2 codes[D];
    __device__ __forceinline__ void load(const uint2* base,int64_t stride){
        #pragma unroll
        for(int p=0;p<D;++p)codes[p]=ldg_stream8(base+p*stride);
        if constexpr(D>=2){
            uint2 a=codes[0],b=codes[1];
            codes[0]=make_uint2(((a.x<<2)&0xccccccccu)|(b.x&0x33333333u),((a.y<<2)&0xccccccccu)|(b.y&0x33333333u));
            codes[1]=make_uint2((a.x&0xccccccccu)|((b.x>>2)&0x33333333u),(a.y&0xccccccccu)|((b.y>>2)&0x33333333u));
        }
    }
    __device__ __forceinline__ uint32_t values(int j,bool upper,bf sc,bf z) const {
        uint32_t v=upper?codes[0].y:codes[0].x;
        if constexpr(D==1)v=(v>>(2*j))&0x00030003u;
        else{
            uint2 packed=codes[j&1];
            v=((upper?packed.y:packed.x)>>(4*(j>>1)))&0x000f000fu;
            #pragma unroll
            for(int p=2;p<D;++p)v=(v<<2)|(((upper?codes[p].y:codes[p].x)>>(2*j))&0x00030003u);
        }
        return word(affine<D>(v,sc,z));
    }
};

#ifdef FLASHRT_SKINNY_LANE_ONLY
} // namespace flash_rt::skinny_a16
#else
template<int MT,int THREADS>
__device__ __forceinline__ void stage_a(bf* sh,const bf* x,int rows,int k,int m0,int g){
    constexpr int pitch=136;
    for(int i=threadIdx.x;i<MT*16*16;i+=THREADS){
        int row=i/16,k0=(i%16)*8;
        int r=m0+row,c=g*128+k0;
        bf* dst=sh+row*pitch+k0;
        if(!(k&7) && !(reinterpret_cast<uintptr_t>(x)&15)) {
            bool ok=r<rows && c<k;
            cp_async_16(dst,ok?x+static_cast<int64_t>(r)*k+c:x,ok);
        } else {
            #pragma unroll
            for(int j=0;j<8;++j)dst[j]=r<rows && c+j<k?x[static_cast<int64_t>(r)*k+c+j]:__float2bfloat16(0);
        }
    }
    asm volatile("cp.async.commit_group;");
}

__device__ __forceinline__ void ldm_a(uint32_t (&a)[4],const bf* sh,int mt,int j){
    int lane=threadIdx.x&31;
    int row=mt*16+(lane&7)+8*((lane>>3)&1),col=16*j+(lane>>4)*8;
    uint32_t addr=static_cast<uint32_t>(__cvta_generic_to_shared(sh+row*136+col));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
        :"=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]):"r"(addr));
}

template<int D,int BN,int NW,int MT,bool FUSED>
__global__ void skinny_slice_hmma_sm120(const bf* __restrict__ x,const uint2* __restrict__ w,
        const bf* __restrict__ scales,const bf* __restrict__ zero,const bf* bias,bf* __restrict__ y,
        float* __restrict__ partial,int* counter,int m,int n,int k,int ng,int split,int tasks){
    constexpr int threads=NW*32,ntw=BN/(8*NW),bt=MT*16;
    constexpr int pitch=136;
    __shared__ __align__(16) bf sh[2][bt*pitch];
    __shared__ int final;
    int nt=(n+7)/8,gridn=(n+BN-1)/BN,lane=threadIdx.x&31,warp=threadIdx.x>>5,gid=lane>>2,q=lane&3;
    int64_t span=static_cast<int64_t>(nt)*ng*32;
    for(int work=blockIdx.x;work<tasks;work+=gridDim.x){
        int outtile=work%(gridn*((m+bt-1)/bt)),part=work/(gridn*((m+bt-1)/bt));
        int m0=(outtile/gridn)*bt,n0=(outtile%gridn)*BN;
        int first=static_cast<int64_t>(ng)*part/split,last=static_cast<int64_t>(ng)*(part+1)/split;
        float acc[MT][ntw][4]={};
        stage_a<MT,threads>(sh[0],x,m,k,m0,first);
        for(int group=first;group<last;++group){
            int slot=(group-first)&1;
            Lane<D> codes[ntw];bf sf[ntw],zc[ntw];
            #pragma unroll
            for(int nj=0;nj<ntw;++nj){
                int tile=n0/8+warp*ntw+nj;
                int64_t bidx=(static_cast<int64_t>(tile)*ng+group);
                if(tile<nt){
                    codes[nj].load(w+bidx*32+lane,span);
                    sf[nj]=scales[bidx*8+gid];zc[nj]=zero[bidx*8+gid];
                }else{
                    #pragma unroll
                    for(int p=0;p<D;++p)codes[nj].codes[p]=make_uint2(0,0);
                    sf[nj]=zc[nj]=__float2bfloat16(0);
                }
            }
            asm volatile("cp.async.wait_group 0;");__syncthreads();
            if(group+1<last)stage_a<MT,threads>(sh[slot^1],x,m,k,m0,group+1);
            #pragma unroll
            for(int j=0;j<8;++j){
                uint32_t aa[MT][4];
                #pragma unroll
                for(int mt=0;mt<MT;++mt)ldm_a(aa[mt],sh[slot],mt,j);
                #pragma unroll
                for(int nj=0;nj<ntw;++nj){
                    uint32_t lo=codes[nj].values(j,false,sf[nj],zc[nj]),hi=codes[nj].values(j,true,sf[nj],zc[nj]);
                    #pragma unroll
                    for(int mt=0;mt<MT;++mt)mma(acc[mt][nj],aa[mt],lo,hi);
                }
            }
            __syncthreads();
        }
        int64_t mn=static_cast<int64_t>(m)*n;
        #pragma unroll
        for(int mt=0;mt<MT;++mt){
            #pragma unroll
            for(int j=0;j<ntw;++j){
                #pragma unroll
                for(int v=0;v<4;++v){
                    int r=m0+mt*16+gid+(v/2)*8,col=n0+(warp*ntw+j)*8+2*q+(v&1);
                    if(r<m && col<n){
                        int64_t pos=static_cast<int64_t>(r)*n+col;
                        if(split==1)y[pos]=__float2bfloat16_rn(acc[mt][j][v]+(bias?__bfloat162float(bias[col]):0.f));
                        else partial[part*mn+pos]=acc[mt][j][v];
                    }
                }
            }
        }
        if constexpr(FUSED){
            if(split>1){
                __threadfence();__syncthreads();
                if(threadIdx.x==0)final=atomicAdd(counter+outtile,1)==split-1;
                __syncthreads();
                if(final){
                    for(int i=threadIdx.x;i<bt*BN;i+=threads){
                        int r=m0+i/BN,col=n0+i%BN;
                        if(r<m&&col<n){
                            int64_t pos=static_cast<int64_t>(r)*n+col;
                            float even=0,odd=0;
                            for(int z=0;z<split;z+=2){
                                even+=__ldcg(partial+z*mn+pos);
                                if(z+1<split)odd+=__ldcg(partial+(z+1)*mn+pos);
                            }
                            y[pos]=__float2bfloat16_rn((even+odd)+(bias?__bfloat162float(bias[col]):0.f));
                        }
                    }
                    __syncthreads();if(threadIdx.x==0)atomicExch(counter+outtile,0);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void skinny_slice_reduce_sm120(const float* p,const bf* bias,bf* y,int64_t mn,int n,int split){
    int64_t i=static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=mn)return;
    float a=0,b=0;
    for(int s=0;s<split;s+=2){a+=p[s*mn+i];if(s+1<split)b+=p[(s+1)*mn+i];}
    y[i]=__float2bfloat16_rn((a+b)+(bias?__bfloat162float(bias[i%n]):0.f));
}

struct Config{int bn,nw,target,limit;bool fused,persistent;};
// target controls desired CTAs per SM when choosing the split count. limit
// caps scratch and the number of K intervals. Variant zero is single-pass.
constexpr Config configs[]={{64,4,0,1,false,false},{32,4,0,1,false,false},
    {32,4,1,8,false,false},{32,4,2,16,true,false},{64,4,2,16,true,true},
    {16,2,0,1,false,false},{128,8,2,16,true,true},{64,4,1,8,false,false}};

int geometry(int m,int n,int k,int sm,int v,int* out){
    if(m<1||n<1||k<1||sm<1||v<0||v>=int(sizeof(configs)/sizeof(Config)))return cudaErrorInvalidValue;
    Config c=configs[v];int mt=m<=16?1:m<=32?2:3;
    int64_t tiles=static_cast<int64_t>((n+c.bn-1)/c.bn)*((m+16*mt-1)/(16*mt));
    int groups=(k+127)/128;
    int64_t wanted=(sm*c.target+tiles-1)/tiles;
    int64_t cap=(8LL<<20)/(4LL*m*n);
    int sp=std::max<int64_t>(1,std::min<int64_t>({groups,c.limit,wanted,cap}));
    if(tiles*sp>2147483647)return cudaErrorInvalidValue;
    out[0]=c.bn;out[1]=16*mt;out[2]=c.nw*32;out[3]=sp;out[4]=int(tiles);out[5]=c.fused;out[6]=c.persistent;
    return 0;
}

template<int BN,int NW,bool fused,int D>
int run(const bf* x,const uint2* w,const bf* s,const bf* z,const bf* b,bf* y,float* work,int* counters,
        int m,int n,int k,int sm,int sp,int nt,bool persistent,cudaStream_t stream){
    int blocks=persistent?min(nt*sp,sm*2):nt*sp;
    #define LAUNCH(MT) skinny_slice_hmma_sm120<D,BN,NW,MT,fused><<<blocks,NW*32,0,stream>>>(x,w,s,z,b,y,work,counters,m,n,k,(k+127)/128,sp,nt*sp)
    if(m<=16){LAUNCH(1);}else if(m<=32){LAUNCH(2);}else{LAUNCH(3);}
    #undef LAUNCH
    cudaError_t err=cudaGetLastError();if(err!=cudaSuccess)return err;
    if(!fused && sp>1){
        int64_t total=static_cast<int64_t>(m)*n;
        skinny_slice_reduce_sm120<<<(total+127)/128,128,0,stream>>>(work,b,y,total,n,sp);
        return cudaGetLastError();
    }
    return 0;
}
}
extern "C" int skinny_a16_pack(const uint32_t* src,uint2* dst,int n,int k,cudaStream_t stream){
    if(!src||!dst||n<1||k<1)return cudaErrorInvalidValue;
    int64_t total=4LL*((n+7)/8)*((k+127)/128)*32;
    flash_rt::skinny_a16::reorder_plane_words<<<(total+255)/256,256,0,stream>>>(src,dst,n,k,(k+127)/128);
    return cudaGetLastError();
}
extern "C" int skinny_a16_geometry(int m,int n,int k,int sm,int var,int* out){
    return flash_rt::skinny_a16::geometry(m,n,k,sm,var,out);
}
extern "C" int skinny_a16_capture(cudaStream_t stream,unsigned long long* id){
    cudaStreamCaptureStatus status;unsigned long long value=0;
    auto e=cudaStreamGetCaptureInfo(stream,&status,&value);
    if(e!=cudaSuccess)return e;
    *id=status==cudaStreamCaptureStatusActive?value:0;
    return 0;
}
extern "C" int skinny_a16_launch(const __nv_bfloat16* x,const uint2* w,const __nv_bfloat16* s,const __nv_bfloat16* z,
      const __nv_bfloat16* b,__nv_bfloat16* y,float* work,int* counters,int m,int n,int k,int sm,int bits,int var,cudaStream_t stream){
    using namespace flash_rt::skinny_a16;
    if(!m)return cudaSuccess;
    int geo[7];if(!x||!w||!s||!z||!y||geometry(m,n,k,sm,var,geo))return cudaErrorInvalidValue;
    if(geo[3]>1&&(!work||(geo[5]&&!counters)))return cudaErrorInvalidValue;
    #define CALL(B,N,F,D) return run<B,N,F,D>(x,w,s,z,b,y,work,counters,m,n,k,sm,geo[3],geo[4],geo[6],stream)
    #define DISP(B,N,F) switch(bits){case 2:CALL(B,N,F,1);case 4:CALL(B,N,F,2);case 6:CALL(B,N,F,3);case 8:CALL(B,N,F,4);default:return cudaErrorInvalidValue;}
    if(geo[0]==16){DISP(16,2,false);}
    if(geo[0]==32){if(geo[5]){DISP(32,4,true);}else{DISP(32,4,false);}}
    if(geo[0]==64){if(geo[5]){DISP(64,4,true);}else{DISP(64,4,false);}}
    DISP(128,8,true);
    #undef DISP
    #undef CALL
}
#endif
