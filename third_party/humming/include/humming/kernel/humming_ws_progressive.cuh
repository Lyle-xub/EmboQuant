// Adapted from vllm-project/humming kernel/humming_ws.cuh and mma/wmma.cuh.
// Single-bank QG128 specialization with native S8 x U8 integer dot products.
// The group affine bias is applied via the producer's activation group sum.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <humming/memory/g2s_progressive.cuh>
#include <humming/datatype/dequant_progressive.cuh>

namespace humming::progressive {

CUDA_INLINE void imma(int (&d)[4], uint4 a, uint2 b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

CUDA_INLINE float epilogue_value(const MsGemm& g, int row, int col, float dot) {
    size_t off = size_t(row)*g.n + col;
    float val = dot*static_cast<const float*>(g.row_scale)[row];
    if (g.bias) val += float(static_cast<const __nv_bfloat16*>(g.bias)[col]);
    if (g.residual) {
        if (g.activation == MS_EPILOGUE_BF16_RESIDUAL)
            val = float(__float2bfloat16_rn(val));
        val += float(static_cast<const __nv_bfloat16*>(g.residual)[off]);
    }
    if (g.activation == 1) val = 0.5f * val * (1.f + erff(val * 0.7071067811865475f));
    if (g.activation == 2) val = val / (1.f + expf(-val));
    return val;
}

CUDA_INLINE void epilogue(const MsGemm& g, int row, int col, float dot) {
    static_cast<__nv_bfloat16*>(g.out)[size_t(row)*g.n + col] =
        __float2bfloat16_rn(epilogue_value(g, row, col, dot));
}

template<int P,int MT,int NW,int KW,int Stages,int LT,int KG,bool WS>
CUDA_INLINE void mainloop(const MsGemm& g, typename Pipeline<NW,KW,Stages,LT>::Storage& sm,
                          float* partial) {
    using Pipe = Pipeline<NW,KW,Stages,LT>;
    constexpr int math = Pipe::MathThreads;
    int m0 = blockIdx.y * (MT*16), n0 = blockIdx.x * (NW*8);
    if constexpr (WS) {
        Pipe::init(sm);
        if (threadIdx.x >= math) {
            Pipe::template produce<P,KG>(sm,g,n0);
            return;
        }
    }
    int warp = threadIdx.x/32, lane = threadIdx.x%32;
    int wn = warp % NW, wk = warp / NW;
    int col0 = n0 + wn*8;
    const int groups = KG ? KG : (g.k+127)/128;
    const int group_bytes = groups*256;
    size_t stride = emboquant::plane_stride(g.n,groups);
    float acc[MT][4]{};
    for (int group0=0, iter=0; group0 < groups; group0+=KW, ++iter) {
        int stage = iter % Stages;
        int kg = group0 + wk;
        if constexpr (WS) mbarrier_wait(&sm.full[stage], (iter / Stages) & 1);
        if (col0 < g.n && kg < groups) {
            auto* planes = static_cast<const uint8_t*>(g.planes);
            int lane_byte = ((lane & 3)/2)*32 + (lane/4)*4 + (lane%2)*2;
            if constexpr (WS) {
                planes = sm.planes[stage][0]+(wn*KW+wk)*256+lane_byte;
                stride = Pipe::Bytes;
            } else {
                planes += size_t(col0/8)*group_bytes + kg*256 + lane_byte;
            }
            int q[MT][4]{};
            #pragma unroll
            for (int t=0;t<4;++t) {
                uint2 b = prefix<P>(planes + t*64,stride);
                #pragma unroll
                for (int mt=0;mt<MT;++mt) {
                    int tile = m0/16+mt;
                    if (tile*16 >= g.m) continue;
                    size_t i = ((size_t(tile)*groups+kg)*4+t)*32+lane;
                    imma(q[mt],static_cast<const uint4*>(g.fp8)[i],b);
                }
            }
            #pragma unroll
            for (int j=0;j<2;++j) {
                int col = col0 + (lane%4)*2+j;
                size_t idx = size_t(col)*groups+kg;
                float scale = float(static_cast<const half*>(g.scales)[idx]) / float(1<<(2*P-2));
                float bias = fmaf(0.5f,scale,float(static_cast<const half*>(g.neg_sz)[idx]));
                #pragma unroll
                for (int mt=0;mt<MT;++mt) {
                    #pragma unroll
                    for (int h=0;h<2;++h) {
                        int row = min(m0+mt*16+lane/4+h*8,g.m-1);
                        float sum = static_cast<const float*>(g.fp8_group_sums)[size_t(row)*groups+kg];
                        int i = h*2+j;
                        acc[mt][i] = fmaf(float(q[mt][i]),scale,fmaf(sum,bias,acc[mt][i]));
                    }
                }
            }
        }
        if constexpr (WS) { __syncwarp(); if (lane==0) mbarrier_arrive(&sm.free[stage]); }
    }
    #pragma unroll
    for (int mt=0;mt<MT;++mt)
        #pragma unroll
        for (int i=0;i<4;++i)
            partial[(mt*4+i)*math + threadIdx.x] = acc[mt][i];
    sync_part_threads<math,math+(WS?LT:0)>();
    for (int i=threadIdx.x; i<MT*16*NW*8; i+=math) {
        int r = i/(NW*8), c = i%(NW*8);
        if (m0+r >= g.m || n0+c >= g.n) continue;
        int idx = ((r/16)*4 + (r%16/8)*2 + c%2)*math + (c/8)*32 + (r%8)*4 + c%8/2;
        float result = partial[idx];
        #pragma unroll
        for (int k=1;k<KW;++k) result += partial[idx+k*NW*32];
        epilogue(g,m0+r,n0+c,result);
    }
}

template<int MT,int NW,int KW,int Stages,int LT,int KG,bool WS>
__global__ void humming_ws(MsGemm g) {
    using Pipe = Pipeline<NW,KW,Stages,LT>;
    __shared__ typename std::conditional<WS,typename Pipe::Storage,uint8_t>::type storage;
    __shared__ float partial[MT*4*Pipe::MathThreads];
    // Exactly one device read and a uniform selection of plane-copy count.
    // The CUDA graph always contains a single kernel node for this dispatch.
    #define DISPATCH(P) mainloop<P,MT,NW,KW,Stages,LT,KG,WS>(g,sm,partial)
    auto& sm = *reinterpret_cast<typename Pipe::Storage*>(&storage);
    switch (*g.route >> 1) {
        case 1: DISPATCH(1); break;
        case 2: DISPATCH(2); break;
        case 3: DISPATCH(3); break;
        default: DISPATCH(4); break;
    }
    #undef DISPATCH
}
}  // namespace humming::progressive
