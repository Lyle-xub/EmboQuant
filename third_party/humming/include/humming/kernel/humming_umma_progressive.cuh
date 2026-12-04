// Adapted from vllm-project/humming kernel/humming_umma.cuh and mma/umma.cuh.
// In Humming's major-order convention the 128 *weight rows* form instruction
// M. Runtime tokens occupy instruction N. This also makes TMEM readout a
// directly coalesced row-major user output.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <humming/utils/ptx/tcgen05.cuh>
#include <humming/utils/ptx/barrier.cuh>
#include <humming/utils/ptx/tma.cuh>
#include "emboquant/api.h"
#include "emboquant/nvfp4_decode.cuh"
#include "emboquant/centered_fixup.cuh"
#include <type_traits>

namespace humming::progressive {
struct UmmaMaps { CUtensorMap x; };

struct CenteredMaps : UmmaMaps { CUtensorMap scale, neg, sfa; };
template<bool Centered> using TileMaps = std::conditional_t<Centered,CenteredMaps,UmmaMaps>;
template<bool Centered> struct CenterData {};
template<> struct CenterData<true> {
    alignas(128) half scale[128*32], neg[128*32];
    alignas(128) uint32_t lut[2048];
    uint64_t copied, correction;
};
template<int Tokens,bool Centered> struct CenterSfa {};
template<int Tokens> struct CenterSfa<Tokens,true> {
    // At most one extra scale atom can be touched by a misaligned token tile.
    static constexpr int atoms = (Tokens+127)/128 + (Tokens%128 && 128%Tokens ? 1:0);
    alignas(128) uint32_t input[atoms][2][128];
};
template<bool Prepared> struct GroupHeaders {};
template<> struct GroupHeaders<true> {
    union { uint2 table[128]; float2 affine[128]; };
};

template<int Tokens,bool Prepared,bool Centered=false>
struct UmmaStage : CenterSfa<Tokens,Centered> {
    alignas(1024) uint8_t x[Tokens][64];
    alignas(512) uint8_t w[128][64];
    static constexpr int Parts = (Tokens+127)/128;
    static constexpr int SfColumns = Parts == 1 ? 12 : 24;
    alignas(16) uint32_t sfw[128], sfx[2][Parts*128];
    GroupHeaders<Prepared && !Centered> header;
};
template<int Tokens,int Stages,bool Prepared,bool Centered=false>
struct UmmaShared : CenterData<Centered> {
    UmmaStage<Tokens,Prepared,Centered> ring[Stages];
    uint64_t full[Stages], ready[Stages], retired[Stages], prepared[Stages];
    uint32_t tmem;
};

#if !defined(__CUDA_ARCH__) || defined(__CUDA_ARCH_FEAT_SM110_ALL)
struct WeightEncoding {
    float slope, offset;
    uint2 lut;
    uint8_t sf;
};

template<int P> CUDA_INLINE WeightEncoding encoding(const MsGemm& g,size_t idx) {
    WeightEncoding e{};
    if constexpr(P==1) {
        const auto *pal=static_cast<const uint8_t*>(g.palette)+idx*3;
        uint32_t v=pal[0],w=pal[1];
        e.lut.x=(v&15) | ((v&240)<<4) | ((w&15)<<16) | ((w&240)<<20);
        e.sf=pal[2];
    } else {
        float step=float(static_cast<const half*>(g.scales)[idx]) / float(1<<(2*P-2));
        float offset=fmaf(0.5f,step,float(static_cast<const half*>(g.neg_sz)[idx]));
        float high=fmaf(float((1<<(2*P))-1),step,offset);
        __nv_fp8_e4m3 bs(fmaxf(fmaxf(fabsf(high),fabsf(offset))*(1.f/6),0x1p-9f));
        e.sf=bs.__x;
        float inv;
        asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(inv) : "f"(float(bs)));
        e.slope=step*inv;
        e.offset=offset*inv;
    }
    return e;
}

CUDA_INLINE uint32_t lut_pair(WeightEncoding const& e,int j) {
    return emboquant::umma::quantize_pair(fmaf(e.slope,float(j),e.offset),
                                          fmaf(e.slope,float(j+8),e.offset));
}

template<int P,int Tokens,int Stages,int Workers,bool Prepared,bool Centered>
CUDA_INLINE void umma_mainloop(MsGemm const& g,TileMaps<Centered> const& maps,UmmaShared<Tokens,Stages,Prepared,Centered>& sm,
                              int n0,int m0) {
    int groups = (g.k+127)/128, tid = threadIdx.x;
    if (tid == 0) {
        for (int kg=0;kg<groups;++kg) {
            int s=kg%Stages, phase=(kg/Stages)&1;
            if(kg >= Stages) mbarrier_wait(&sm.retired[s],phase ^ 1,"previous MMA timed out");
            auto &st=sm.ring[s];
            if constexpr(Centered) {
                tma_expect_tx(&sm.full[s],sizeof(st.x)+sizeof(st.input));
                tma_load_2d(&maps.sfa,st.input,&sm.full[s],kg*256,m0/128);
            } else tma_expect_tx(&sm.full[s],sizeof(st.x));
            tma_load_2d(&maps.x,st.x,&sm.full[s],kg*64,m0);
        }
    } else if (tid == 32) {
        for (int kg=0;kg<groups;++kg) {
            int s=kg%Stages, phase=(kg/Stages)&1;
            auto &st=sm.ring[s];
            mbarrier_wait(&sm.ready[s],phase,"transcoded stage timed out");
            tcgen05_fence_after_thread_sync();
            constexpr int parts=UmmaStage<Tokens,Prepared>::Parts;
            constexpr int input_sf_base = 4*parts;
            int sfbase=sm.tmem+Tokens+s*UmmaStage<Tokens,Prepared>::SfColumns;
            tcgen05_cp_scale<1>(sfbase,st.sfw);
            #pragma unroll
            for (int h=0;h<2;++h) {
                int activation_sf = sfbase+input_sf_base + h*(4*parts);
                #pragma unroll
                for(int part=0;part<parts;++part)
                    tcgen05_cp_scale<1>(activation_sf+4*part,st.sfx[h]+128*part);
                tcgen05_mma_mxf4nvf4<Tokens,16,true>(
                    sm.tmem, tcgen05_smem_desc<64>(st.w[0]+h*32),
                    tcgen05_smem_desc<64>(st.x[0]+h*32),sfbase,activation_sf,0,kg||h);
            }
            tcgen05_commit(cast_smem_ptr_to_uint(&sm.retired[s]));
        }
    } else if(Prepared && tid>=64 && tid<128) {
        // These two warps prepare each group once, overlapping metadata
        // loads and the W4 palette construction with asynchronous TMA.
        if constexpr(Prepared) {
            for(int kg=0;kg<groups;++kg) {
                int s=kg%Stages,phase=(kg/Stages)&1;
                auto& st=sm.ring[s];
                if(kg>=Stages)mbarrier_wait(&sm.retired[s],phase^1);
                #pragma unroll
                for(int r=tid-64;r<128;r+=64) {
                    size_t idx=size_t(min(n0+r,g.n-1))*groups+kg;
                    uint8_t sf;
                    if constexpr(Centered) {
                        float scale = groups<=32 ? float(sm.scale[r*groups+kg]) :
                            float(static_cast<const half*>(g.scales)[idx]);
                        sf = emboquant::centered::sfw<P>(scale);
                    } else {
                        WeightEncoding e=encoding<P>(g,idx);
                        sf=e.sf;
                        if constexpr(P==1) {
                            st.header.table[r]=e.lut;
                        } else if constexpr(P==2) {
                            uint32_t v[2]={};
                            #pragma unroll
                            for(int j=0;j<8;++j) v[j/4]|=lut_pair(e,j)<<(8*(j%4));
                            st.header.table[r]=make_uint2(v[0],v[1]);
                        } else st.header.affine[r]=make_float2(e.slope,e.offset);
                    }
                    st.sfw[(r%32)*4+r/32]=uint32_t(sf)*0x01010101u;
                }
                __syncwarp();
                if(tid%32==0)mbarrier_arrive(&sm.prepared[s]);
            }
        }
    } else if(tid>=128) {
        int work=tid-128;
        constexpr int packets = (1024 + Workers - 1) / Workers;
        uint32_t pending[packets][P];
        auto load = [&](int kg) {
            const int tiles = (g.n + 7) / 8;
            const size_t stride = size_t(tiles) * groups * 64;
#pragma unroll
            for (int j = 0; j < packets; ++j) {
                int i = work + j * Workers;
                int tile = n0 / 8 + i / 64;
                int in_tile = Prepared ? i % 64 : (i % 8) * 8 + (i / 8) % 8;
#pragma unroll
                for (int p = 0; p < P; ++p) {
                    pending[j][p] = 0;
                    if (i < 1024 && tile < tiles) {
                        size_t off = p * stride + (size_t(tile) * groups + kg) * 64 + in_tile;
                        pending[j][p] = __ldg(static_cast<const uint32_t*>(g.planes) + off);
                    }
                }
            }
        };
        load(0);
        for (int kg=0;kg<groups;++kg) {
            int s=kg%Stages, phase=(kg/Stages)&1;
            auto &st=sm.ring[s];
            uint32_t digits[packets][P];
#pragma unroll
            for (int j = 0; j < packets; ++j)
#pragma unroll
                for (int p = 0; p < P; ++p)
                    digits[j][p] = pending[j][p];
            if (kg + 1 < groups) load(kg + 1);
            if(kg >= Stages) mbarrier_wait(&sm.retired[s],phase ^ 1,"previous MMA timed out");
            if constexpr(Centered) mbarrier_wait(&sm.full[s],phase,"full input stage timed out");
            for(int token=work;token<UmmaStage<Tokens,Prepared>::Parts*128;token+=Workers) {
                int row=m0+token, sfindex=(token/128)*128+(token%32)*4+(token%128)/32;
                const auto* sf=static_cast<const uint32_t*>(g.sfa);
                size_t src=(size_t(row/128)*groups+kg)*256 + row%32*4+(row%128)/32;
                #pragma unroll
                for(int h=0;h<2;++h) {
                    if constexpr(Centered) {
                        st.sfx[h][sfindex] = token<Tokens && row<g.m
                            ? st.input[row/128-m0/128][h][row%32*4+(row%128)/32] : 0;
                    } else st.sfx[h][sfindex] = token<Tokens && row<g.m ? sf[src+h*128] : 0;
                }
            }
            if constexpr(!Centered) mbarrier_wait(&sm.full[s],phase,"full input stage timed out");
            if constexpr(Prepared) mbarrier_wait(&sm.prepared[s],phase,"scale stage timed out");
            #pragma unroll
            for(int i=work;i<1024;i+=Workers) {
                int r, k16;
                WeightEncoding e{};
                if constexpr(Prepared) {
                    r=(i/64)*8+i%8; k16=(i/8)%8;
                    if constexpr(!Centered) {
                        if constexpr(P<=2) e.lut=st.header.table[r];
                        else {auto a=st.header.affine[r];e.slope=a.x;e.offset=a.y;}
                    }
                } else {
                    r=i/8; k16=i%8;
                    e=encoding<P>(g,size_t(min(n0+r,g.n-1))*groups+kg);
                    if constexpr(P==2) {
                        // Each subgroup of eight lanes forms a 16-entry LUT.
                        uint32_t q=lut_pair(e,k16)<<(8*(k16&3));
                        q |= __shfl_xor_sync(0xffffffff,q,1);
                        q |= __shfl_xor_sync(0xffffffff,q,2);
                        e.lut.x=__shfl_sync(0xffffffff,q,0,8);
                        e.lut.y=__shfl_sync(0xffffffff,q,4,8);
                    }
                    if(k16==0) st.sfw[(r%32)*4+r/32]=uint32_t(e.sf)*0x01010101u;
                }
                int byte=(8*k16)^((r&6)<<3);
                auto *out = reinterpret_cast<uint2*>(&st.w[r][byte]);
                if constexpr(Centered)
                    *out = emboquant::centered::decode16<P>(digits[(i-work)/Workers],1,sm.lut);
                else *out = emboquant::umma::decode16<P>(digits[(i-work)/Workers],1,e.slope,e.offset,e.lut);
            }
            tma_fence_async_shared();
            __syncwarp();
            if ((work&31)==0) mbarrier_arrive(&sm.ready[s]);
        }
    }
    mbarrier_wait(&sm.retired[(groups-1)%Stages],((groups-1)/Stages)&1,"final MMA timed out");
    tcgen05_fence_after_thread_sync();
}
#endif

template<int Tokens,int Stages,int Workers,bool Prepared,bool Centered=false>
__global__ void humming_umma(const __grid_constant__ TileMaps<Centered> maps,MsGemm g) {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM110_ALL)
    __trap();
#else
    extern __shared__ __align__(1024) char storage[];
    auto& sm=*reinterpret_cast<UmmaShared<Tokens,Stages,Prepared,Centered>*>(storage);
    constexpr int cols=static_next_power_of_2(Tokens+UmmaStage<Tokens,Prepared>::SfColumns*Stages);
    const int tid=threadIdx.x, n0=blockIdx.x*128, m0=blockIdx.y*Tokens;
    const int groups=(g.k+127)/128;
    if(tid<Stages) {
        auto init=[] (uint64_t* bar,uint32_t count) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::
                "r"(cast_smem_ptr_to_uint(bar)),"r"(count) : "memory");
        };
        if constexpr(Centered) { if(tid==0) init(&sm.copied,1); }
        init(&sm.full[tid],1); init(&sm.ready[tid],Workers/32); if constexpr(Prepared) init(&sm.prepared[tid],2); init(&sm.retired[tid],1);
    }
    if(tid<32) tcgen05_alloc<cols>(cast_smem_ptr_to_uint(&sm.tmem));
    mbarrier_init_sync<false>();
    if constexpr(Centered) {
        if(groups<=32) {
            if(n0+128<=g.n) {
                if(tid==0) {
                    tma_expect_tx(&sm.copied,128*groups*4);
                    tma_load_2d(&maps.scale,sm.scale,&sm.copied,0,n0/128*groups);
                    tma_load_2d(&maps.neg,sm.neg,&sm.copied,0,n0/128*groups);
                }
                mbarrier_wait(&sm.copied,0,"center meta TMA timeout");
            } else {
                for(int i=tid;i<128*groups;i+=blockDim.x) {
                    size_t src=size_t(min(n0+i/groups,g.n-1))*groups+i%groups;
                    sm.scale[i]=static_cast<const half*>(g.scales)[src];
                    sm.neg[i]=static_cast<const half*>(g.neg_sz)[src];
                }
            }
        }
        if((*g.route>>1)==3) emboquant::centered::fill<3>(sm.lut);
        if((*g.route>>1)==4) emboquant::centered::fill<4>(sm.lut);
        __syncthreads();
    }
    #define DISPATCH(P) umma_mainloop<P,Tokens,Stages,Workers,Prepared,Centered>(g,maps,sm,n0,m0)
    switch(*g.route>>1) {
        case 1: DISPATCH(1); break;
        case 2: DISPATCH(2); break;
        case 3: DISPATCH(3); break;
        default: DISPATCH(4); break;
    }
    #undef DISPATCH
    // Idle producer/issue lanes may reach a later parity before any stage
    // has wrapped. Join the elected issuer before any warp reads its TMEM.
    __syncthreads();
    tcgen05_fence_after_thread_sync();
    if constexpr(Centered) {
        static_assert(sizeof(sm.ring)>=sizeof(CorrectionTile<Tokens>));
        auto &tile=*reinterpret_cast<CorrectionTile<Tokens>*>(sm.ring);
        #define FIXUP(P) centered_fixup<P,Tokens>(g,m0,n0,sm.tmem,tile,&sm.correction,groups<=32?sm.scale:nullptr,groups<=32?sm.neg:nullptr)
        switch(*g.route>>1) {
            case 1: FIXUP(1); break;
            case 2: FIXUP(2); break;
            case 3: FIXUP(3); break;
            default: FIXUP(4);
        }
        #undef FIXUP
    }
    for(int j=tid/128*8;j<Tokens;j+=(Workers+128)/128*8) {
        uint32_t v[8];
        tcgen05_ld_32x32b_x8(sm.tmem+j+((tid&96)<<16),v);
        tcgen05_wait_ld();
        #pragma unroll
        for(int h=0;h<8;++h) {
            int row=m0+j+h,col=n0+(tid%128);
            if(row<g.m && col<g.n) {
                size_t i=size_t(row)*g.n+col;
                float z=__uint_as_float(v[h]);
                if(g.bias) z+=float(static_cast<const __nv_bfloat16*>(g.bias)[col]);
                if(g.residual) z+=float(static_cast<const __nv_bfloat16*>(g.residual)[i]);
                static_cast<__nv_bfloat16*>(g.out)[i]=__float2bfloat16_rn(z);
            }
        }
    }
    tcgen05_fence_before_thread_sync();
    __syncthreads();
    if(tid<32) tcgen05_dealloc<cols>(sm.tmem);
#endif
}
}  // namespace humming::progressive
