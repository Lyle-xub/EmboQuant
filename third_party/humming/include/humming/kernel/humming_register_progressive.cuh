// Humming's WMMA::run nests warp N fragments inside each K iteration.
// For aligned action shapes, keep each A fragment live across NF weight
// fragments and unroll the QG128 groups. NF*8*NW must divide N.
#pragma once
#include <humming/kernel/humming_ws_progressive.cuh>
#include <humming/datatype/quad_prefix.cuh>

namespace humming::progressive {
// A four-lane group owns two consecutive columns per lane at a fixed row.
// Gather its four rounded pairs into a single naturally aligned global store.
// Contiguous BF16 views can start at any two-byte boundary in the public API.
CUDA_INLINE void store_register_row(const MsGemm& g, int row, int col0,
                                    const float* dot) {
    if (row >= g.m) return;
    const int lane = threadIdx.x % 32, col = col0 + 2 * (lane % 4);
    auto* out = static_cast<__nv_bfloat16*>(g.out) + size_t(row) * g.n + col0;
    if (col0 + 8 > g.n || (reinterpret_cast<uintptr_t>(out) & 15)) {
        if (col < g.n) epilogue(g, row, col, dot[0]);
        if (col + 1 < g.n) epilogue(g, row, col + 1, dot[1]);
        return;
    }
    float lo = epilogue_value(g, row, col, dot[0]);
    float hi = epilogue_value(g, row, col + 1, dot[1]);
    uint32_t pair;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pair) : "f"(hi), "f"(lo));
    const unsigned mask = 0xfu << (lane & ~3);
    uint4 packed = make_uint4(pair, __shfl_sync(mask, pair, 1, 4),
                              __shfl_sync(mask, pair, 2, 4),
                              __shfl_sync(mask, pair, 3, 4));
    if ((lane & 3) == 0) *reinterpret_cast<uint4*>(out) = packed;
}

template<int P,int MT,int NF,int KW,int KG,int NW,bool Quad=false>
__device__ void register_tile(MsGemm const& g,float* partial,int n0) {
    constexpr int threads=NW*KW*32, tile_n=NW*8*NF;
    int lane=threadIdx.x%32,warp=threadIdx.x/32, wn=warp%NW, wk=warp/NW;
    if constexpr (KW == 1 && NF == 1) {
        if (n0 + wn * 8 >= g.n) return;
    }
    float acc[NF][MT][4]{};
    const int groups=KG ? KG : (g.k+127)/128;
    const int m0 = blockIdx.y * MT * 16;
    size_t stride=emboquant::plane_stride(emboquant::effective_plane_rows(g.n, g.plane_rows), groups);
    const uint8_t* src=static_cast<const uint8_t*>(g.planes)
        + size_t(n0/8+wn)*groups*256 + (lane%4/2)*32+(lane/4)*4+(lane%2)*2;
    #pragma unroll
    for (int kg=wk;kg<groups;kg+=KW) {
        int dots[NF][MT][4]{};
        if constexpr(Quad) {
            #pragma unroll
            for(int half=0;half<2;++half) {
                uint2 b[NF][2];
                #pragma unroll
                for(int nf=0;nf<NF;++nf) {
                    auto* base=static_cast<const uint32_t*>(g.planes)
                        + size_t(n0/8+wn+nf*NW)*groups*64 + kg*64 + half*32
                        + (lane%4)*8 + lane/4;
                    quad_prefix<P>(base,stride/4,b[nf]);
                }
                #pragma unroll
                for(int t=0;t<2;++t) {
                    #pragma unroll
                    for(int mt=0;mt<MT;++mt) {
                        if(m0+mt*16 >= g.m) continue;
                        uint4 a=static_cast<const uint4*>(g.fp8)[(((m0/16+mt)*groups+kg)*4+2*half+t)*32+lane];
                        #pragma unroll
                        for(int nf=0;nf<NF;++nf) imma(dots[nf][mt],a,b[nf][t]);
                    }
                }
            }
        } else {
        #pragma unroll
        for (int t=0;t<4;++t) {
            uint2 b[NF];
            #pragma unroll
            for(int nf=0;nf<NF;++nf) b[nf]=prefix<P>(src+nf*NW*groups*256+kg*256+t*64,stride);
            #pragma unroll
            for(int mt=0;mt<MT;++mt) {
                if (m0+mt*16 >= g.m) continue;
                uint4 a=static_cast<const uint4*>(g.fp8)[(((m0/16+mt)*groups+kg)*4+t)*32+lane];
                #pragma unroll
                for(int nf=0;nf<NF;++nf) imma(dots[nf][mt],a,b[nf]);
            }
        }
        }
        float sums[MT][2];
        #pragma unroll
        for(int mt=0;mt<MT;++mt)
            #pragma unroll
            for(int rr=0;rr<2;++rr) {
                int row=min(m0+mt*16+lane/4+rr*8,g.m-1);
                sums[mt][rr]=static_cast<const float*>(g.fp8_group_sums)[row*groups+kg];
            }
        #pragma unroll
        for(int nf=0;nf<NF;++nf) {
            int col=n0+(wn+nf*NW)*8+2*(lane%4);
            #pragma unroll
            for(int j=0;j<2;++j) {
                int idx=(col+j)*groups+kg;
                float scale=float(static_cast<const half*>(g.scales)[idx]) / float(1<<(2*P-2));
                float a=fmaf(0.5f,scale,float(static_cast<const half*>(g.neg_sz)[idx]));
                #pragma unroll
                for(int mt=0;mt<MT;++mt)
                    #pragma unroll
                    for(int rr=0;rr<2;++rr) {
                        int i=rr*2+j;
                        acc[nf][mt][i]=fmaf(float(dots[nf][mt][i]),scale,fmaf(sums[mt][rr],a,acc[nf][mt][i]));
                    }
            }
        }
    }
    #pragma unroll
    for(int nf=0;nf<NF;++nf) {
        #pragma unroll
        for(int mt=0;mt<MT;++mt) {
            if constexpr(KW==1) {
                #pragma unroll
                for(int rr=0;rr<2;++rr) {
                    store_register_row(g, m0+mt*16+lane/4+rr*8,
                                       n0+(wn+nf*NW)*8, &acc[nf][mt][2*rr]);
                }
            } else {
                #pragma unroll
                for(int i=0;i<4;++i) {
                    partial[((nf*MT+mt)*4+i)*threads+threadIdx.x]=acc[nf][mt][i];
                }
            }
        }
    }
    if constexpr(KW>1) {
        __syncthreads();
        for(int i=threadIdx.x;i<min(g.m-m0,MT*16)*tile_n;i+=threads) {
            int row=i/tile_n,c=i%tile_n,nf=c/(NW*8);
            int idx=(((nf*MT+row/16)*4 + row%16/8*2+c%2)*threads + (c/8%NW)*32+(row%8)*4+c%8/2);
            float dot=partial[idx];
            #pragma unroll
            for(int k=1;k<KW;++k)dot+=partial[idx+k*NW*32];
            if(n0+c<g.n)epilogue(g,m0+row,n0+c,dot);
        }
    }
}

template<int MT,int NF,int KW,int KG,int NW,bool Quad=false>
__global__ void humming_register(MsGemm g) {
    float* partial = nullptr;
    if constexpr (KW > 1) {
        __shared__ float local_parts[MT*NF*KW*NW*128];
        partial = local_parts;
    }
    int n0=blockIdx.x*NF*NW*8;
    switch(*g.route>>1) {
        case 1:return register_tile<1,MT,NF,KW,KG,NW,Quad>(g,partial,n0);
        case 2:return register_tile<2,MT,NF,KW,KG,NW,Quad>(g,partial,n0);
        case 3:return register_tile<3,MT,NF,KW,KG,NW,Quad>(g,partial,n0);
        default:return register_tile<4,MT,NF,KW,KG,NW,Quad>(g,partial,n0);
    }
}

// For small M, dispatch without splitting K when N supplies a full wave
// of CTAs. A warp owns a complete 8-column tile across all K groups.
inline int direct_tile_width(const MsGemm& g) {
    if (g.m > 64) return 0;
    if (g.n / 64 >= 20) return 64;
    if (g.n / 32 >= 20) return 32;
    return 0;
}

template<bool Quad, int MT, int NW, int KG=0>
inline int launch_direct(const MsGemm& g, cudaStream_t stream) {
    constexpr int width = 8 * NW;
    dim3 grid((g.n + width - 1) / width, (g.m + 16 * MT - 1) / (16 * MT));
    humming_register<MT,1,1,KG,NW,Quad><<<grid,NW*32,0,stream>>>(g);
    return cudaGetLastError();
}

template<bool Quad>
inline int launch_direct(const MsGemm& g, cudaStream_t stream, int width) {
    // Retain full unrolling of the fixed QG128 count on AOT shapes.
#define HUMMING_SCHEDULE(M,N,K,MT,NW,KW,WS,NF)                                        \
    if constexpr ((M) <= 64 && (N) / 32 >= 20)                                        \
        if (g.m == M && g.n == N && g.k == K)                                          \
            return launch_direct<Quad,MT,((N) / 64 >= 20 ? 8 : 4),((K)+127)/128>(g,stream);
#include <humming/kernel/progressive_schedules.inc>
#undef HUMMING_SCHEDULE
    if (g.m <= 16 || g.m > 32)
        return width == 64 ? launch_direct<Quad,1,8>(g,stream) : launch_direct<Quad,1,4>(g,stream);
    return width == 64 ? launch_direct<Quad,2,8>(g,stream) : launch_direct<Quad,2,4>(g,stream);
}
}  // namespace humming::progressive
