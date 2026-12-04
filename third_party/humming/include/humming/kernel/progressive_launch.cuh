#pragma once
#include <type_traits>
#include <humming/kernel/humming_register_progressive.cuh>

namespace humming::progressive {
// NF=0 selects the general (staged or register-fed) scheduler. Positive NF
// selects the full-tile A-reuse schedule profiled for a concrete shape.
template<int MT,int NW,int KW,int KG=0,bool WS=true,int NF=0>
inline int launch(MsGemm const& g,cudaStream_t stream) {
    constexpr int LT=32;
    if constexpr(NF>0) {
        static_assert(!WS && KG>0);
        if ((g.k+127)/128!=KG || g.n%(NF*NW*8)!=0)
            return cudaErrorInvalidValue;
        dim3 grid(g.n/(NF*8*NW), (g.m+16*MT-1)/(16*MT));
        humming_register<MT,NF,KW,KG,NW><<<grid,KW*NW*32,0,stream>>>(g);
    } else {
        dim3 grid((g.n+NW*8-1)/(NW*8),(g.m+MT*16-1)/(MT*16));
        humming_ws<MT,NW,KW,2,LT,KG,WS>
            <<<grid,NW*KW*32+(WS?LT:0),0,stream>>>(g);
    }
    return cudaGetLastError();
}
}  // namespace humming::progressive
