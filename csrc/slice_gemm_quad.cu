#include <humming/kernel/humming_register_progressive.cuh>
#include <humming/kernel/humming_transposed_progressive.cuh>

namespace {
template<int MT,int NF,int KW,int KG,int NW>
int launch(const MsGemm& g,cudaStream_t stream) {
    constexpr int width=8*NF*NW;
    dim3 grid((g.n+width-1)/width,(g.m+16*MT-1)/(16*MT));
    humming::progressive::humming_register<MT,NF,KW,KG,NW,true>
        <<<grid,KW*NW*32,0,stream>>>(g);
    return cudaGetLastError();
}
template<int Tokens, int Groups, int KW, bool ContiguousK = false, bool PairStore = false,
         int NW = 1, bool Swizzle = false>
int launch_transposed(const MsGemm& g, cudaStream_t stream) {
    constexpr int row_tiles = (Tokens + 15) / 16;
    humming::progressive::humming_transposed<row_tiles,2,KW,Groups,NW,Tokens,
                                           ContiguousK,PairStore,Swizzle>
        <<<g.n/(16*NW),KW*NW*32,0,stream>>>(g);
    return cudaGetLastError();
}
template<int NW>
int launch_transposed_dynamic(const MsGemm& g, cudaStream_t stream) {
    constexpr int kw = 4;
    dim3 grid(g.n / (16 * NW), (g.m + 15) / 16);
    humming::progressive::humming_transposed<1,2,kw,0,NW,0,false,true,true>
        <<<grid,kw*NW*32,0,stream>>>(g);
    return cudaGetLastError();
}

// Decode each active weight fragment once for the complete action sequence.
// The narrow/wide variants let the profiler compare 16 and 32 output columns
// per CTA, including a different K-warp count on the short GR00T projections.
template<int NW>
int launch_model_transposed(const MsGemm& g, cudaStream_t stream) {
    const int groups = (g.k + 127) / 128;
    if (g.m == 41) {
        if (groups == 12) return launch_transposed<41,12,NW == 1 ? 4 : 3,false,true,NW,true>(g,stream);
        if (groups == 24) return launch_transposed<41,24,4,true,true,NW,true>(g,stream);
        // Keep the 32-column CTA within the register file. A runtime loop
        // bound avoids unrolling 12 iterations of six-token-fragment IMMA.
        if (groups == 48) {
            if constexpr (NW == 2) return launch_transposed<41,0,4,true,true,2,true>(g,stream);
            return launch_transposed<41,48,8,true,true,1,true>(g,stream);
        }
    }
    if (g.m == 50) {
        if (groups == 6) return launch_transposed<50,6,3,true,true,NW,true>(g,stream);
        if (groups == 8) return launch_transposed<50,8,4,true,true,NW,true>(g,stream);
        if (groups == 12) return launch_transposed<50,12,4,true,true,NW,true>(g,stream);
        if (groups == 16) return launch_transposed<50,16,4,true,true,NW,true>(g,stream);
    }
    if (g.m == 34) {
        if (groups == 6) return launch_transposed<34,6,3,true,true,NW,true>(g,stream);
        if (groups == 24) return launch_transposed<34,24,6,true,true,NW,true>(g,stream);
    }
    if (g.m == 21 && groups == 16)
        return launch_transposed<21,16,4,true,true,NW,true>(g,stream);
    if (g.m == 10 && groups == 32)
        return launch_transposed<10,32,8,true,true,NW,true>(g,stream);
    if (g.m == 4) {
        if (groups == 2) return launch_transposed<4,2,2,false,true,NW,true>(g,stream);
        if (groups == 12) return launch_transposed<4,12,4,true,true,NW,true>(g,stream);
    }
    return launch_transposed_dynamic<NW>(g,stream);
}

template<int M, int KG, int KW, int NW>
int launch_prefetch(const MsGemm &g, cudaStream_t stream) {
    constexpr int bytes = NW == 1 ? 0 : KW * ((M + 15) / 16) * 128 * sizeof(uint4);
    auto kernel = humming::progressive::transposed_prefetch<M,KG,KW,NW>;
    if constexpr (bytes) {
        auto rc = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (rc != cudaSuccess) return rc;
    }
    kernel<<<g.n / (16 * NW), KW * NW * 32, bytes, stream>>>(g);
    return cudaGetLastError();
}

template<bool Shared>
int launch_action_prefetch(const MsGemm &g, cudaStream_t stream) {
    if (g.cta_group != 1 || g.n % (Shared ? 64 : 16)) return cudaErrorNotSupported;
    const int groups = (g.k + 127) / 128;
    if (g.m == 10) {
        if (groups == 8) {
            if (g.n >= 2048) return launch_prefetch<10,8,1,Shared ? 4 : 1>(g,stream);
            return launch_prefetch<10,8,2,Shared ? 2 : 1>(g,stream);
        }
        if (groups == 16) return launch_prefetch<10,16,2,Shared ? 2 : 1>(g,stream);
        if (groups == 32) return launch_prefetch<10,32,4,Shared ? 2 : 1>(g,stream);
    }
    if (g.m == 34) {
        if (groups == 6) {
            if (g.n >= 2048) return launch_prefetch<34,6,1,Shared ? 4 : 1>(g,stream);
            return launch_prefetch<34,6,2,Shared ? 2 : 1>(g,stream);
        }
        if (groups == 24) return launch_prefetch<34,24,4,Shared ? 2 : 1>(g,stream);
    }
    if (g.m == 41) {
        if (groups == 12) return launch_prefetch<41,12,3,Shared ? 2 : 1>(g,stream);
        if (groups == 24) return launch_prefetch<41,24,4,Shared ? 2 : 1>(g,stream);
        if (groups == 48) return launch_prefetch<41,48,Shared ? 4 : 6,Shared ? 2 : 1>(g,stream);
    }
    if (g.m == 50) {
        if (groups == 6) {
            if (g.n >= 2048) return launch_prefetch<50,6,2,Shared ? 4 : 1>(g,stream);
            return launch_prefetch<50,6,3,Shared ? 2 : 1>(g,stream);
        }
        if (groups == 8) return launch_prefetch<50,8,4,Shared ? 2 : 1>(g,stream);
        if (groups == 12) return launch_prefetch<50,12,4,Shared ? 2 : 1>(g,stream);
        if (groups == 16) return launch_prefetch<50,16,4,Shared ? 2 : 1>(g,stream);
    }
    return cudaErrorNotSupported;
}

}
int ms_launch_quad(const MsGemm& g,cudaStream_t stream) {
    if(g.fp8_layout!=4 || !g.fp8_group_sums || !g.row_scale) return cudaErrorInvalidValue;
    if (g.engine == 68) return launch_action_prefetch<false>(g,stream);
    if (g.engine == 69) return launch_action_prefetch<true>(g,stream);
    if (g.engine == 23) {
        if (g.cta_group != 1 || g.m <= 0 || g.m > 64 || g.n % 32)
            return cudaErrorNotSupported;
        if (g.m != 40 || (g.k + 127) / 128 != 12)
            return launch_model_transposed<2>(g,stream);
        if (g.n <= 1536) return launch_transposed<40,12,3,false,true,2,true>(g,stream);
        if (!g.bias && !g.residual && !g.activation && (reinterpret_cast<uintptr_t>(g.out) & 3u) == 0) {
            humming::progressive::humming_transposed_action_plain<<<g.n / 16, 128, 0, stream>>>(g);
            return cudaGetLastError();
        }
        return launch_transposed<40,12,4,false,true,1,true>(g,stream);
    }
    if (g.engine == 17) {
        if (g.cta_group != 1 || g.m <= 0 || g.m > 64 || g.n % 16) return cudaErrorNotSupported;
        const int groups = (g.k + 127) / 128;
        if (g.m == 40 && groups == 12) return launch_transposed<40,12,4,false,true>(g,stream);
        if (g.m == 32 && groups == 6) {
            // The paired-output warp reads each partial from a distinct SMEM bank.
            if (g.n == 2304 && g.k == 768) return launch_transposed<32,6,3,true,true,1,true>(g,stream);
            if (g.n <= 2304) return launch_transposed<32,6,3,true,true>(g,stream);
            return launch_transposed<32,6,2>(g,stream);
        }
        if (g.m == 16 && groups == 6) return launch_transposed<16,6,4>(g,stream);
        if (g.m == 10 && groups == 16) return launch_transposed<10,16,4,true>(g,stream);
        if (g.m == 10 && groups == 8) {
            if (g.n <= 2048) return launch_transposed<10,8,3>(g,stream);
            return launch_transposed<10,8,2>(g,stream);
        }
        return launch_model_transposed<1>(g,stream);
    }
    int direct_width = humming::progressive::direct_tile_width(g);
    if (g.engine != 13 && direct_width)
        return humming::progressive::launch_direct<true>(g,stream,direct_width);
#define HUMMING_SCHEDULE(M,N,K,MT,NW,KW,WS,NF) \
    if constexpr ((NF) > 0)                                                             \
        if(g.m==M && g.n==N && g.k==K) return launch<MT,NF,KW,(K+127)/128,NW>(g,stream);
#include <humming/kernel/progressive_schedules.inc>
#undef HUMMING_SCHEDULE
    // A single 8-column fragment also covers a partial last bank tile.
    if(g.n%32) return launch<1,1,2,0,1>(g,stream);
    return launch<2,4,2,0,1>(g,stream);
}
