#include <humming/kernel/progressive_launch.cuh>

using humming::progressive::launch;

int ms_launch_humming(const MsGemm& g,cudaStream_t stream) {
    if (g.m<=0 || g.n<=0 || g.k<=0 || g.fp8_layout!=2 || !g.fp8 || !g.fp8_group_sums ||
        !g.row_scale || !g.out || !g.planes || !g.route || !g.scales || !g.neg_sz ||
        g.activation<0 || (g.activation>2 && g.activation != MS_EPILOGUE_GELU_TANH)) return cudaErrorInvalidValue;
    int direct_width = humming::progressive::direct_tile_width(g);
    if (g.engine != 14 && direct_width)
        return humming::progressive::launch_direct<false>(g,stream,direct_width);
    #define HUMMING_SCHEDULE(M,N,K,MT,NW,KW,WS,NF) \
        if (g.m==(M) && g.n==(N) && g.k==(K)) \
            return launch<MT,NW,KW,((K)+127)/128,WS,NF>(g,stream);
    #include <humming/kernel/progressive_schedules.inc>
    #undef HUMMING_SCHEDULE
    if (g.m<=16) return launch<1,2,4>(g,stream);
    if (g.m<=32) return launch<2,2,4>(g,stream);
    return launch<3,2,4>(g,stream);
}
