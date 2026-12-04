#include "emboquant/persistent_umma.cuh"

// One transposed weight tile spans 128 output channels per cooperating SM.
// Multiple token panels share the decoded weight operand on each K step.
int ms_launch_persistent(const MsGemm &g, cudaStream_t stream) {
    using namespace emboquant::persistent;
    const bool paired_groups = ((g.k + 127) / 128) % 2 == 0;
    if (g.cta_group == 1) {
        if (g.m <= 16 && paired_groups)
            return launch<1, 16, 1, 2, 2, 256>(g, stream);
        if (g.m <= 32 && paired_groups)
            return launch<1, 32, 1, 2, 2, 256>(g, stream);
        if (g.m <= 40)
            return launch<1, 40, 1, 1, 3, 512>(g, stream);
        if (g.m <= 152 && paired_groups)
            return launch<1, 152, 1, 2, 2, 512>(g, stream);
        if (g.m <= 256)
            return launch<1, 128, 1, 1, 3, 512>(g, stream);
        if (g.m == 287)
            return launch<1, 144, 2, 1, 3, 512>(g, stream);
        return launch<1, 128, 2, 1, 3, 512>(g, stream);
    }
    if (g.m <= 16 && paired_groups)
        return launch<2, 16, 1, 2, 2, 256>(g, stream);
    if (g.m <= 32 && paired_groups)
        return launch<2, 32, 1, 2, 2, 256>(g, stream);
    if (g.m <= 48)
        return launch<2, 48, 1, 1, 2, 256>(g, stream);
    if (g.m <= 160 && paired_groups)
        return launch<2, 160, 1, 2, 2, 512>(g, stream);
    if (g.m <= 256)
        return launch<2, 128, 1, 1, 3, 512, false>(g, stream);
    if (g.m == 287)
        return launch<2, 144, 2, 1, 3, 512, false>(g, stream);
    if (g.n >= 16384 && paired_groups)
        return launch<2, 256, 1, 2, 2, 512, false>(g, stream);
    if (paired_groups)
        return launch<2, 128, 2, 2, 2, 512, false>(g, stream);
    return launch<2, 128, 2, 1, 3, 512, false>(g, stream);
}

int ms_launch_persistent_i8(const MsGemm &g, cudaStream_t stream) {
    using namespace emboquant::persistent;
    if (g.cta_group == 1) {
        if (g.m <= 16)
            return launch<1, 16, 1, 1, 3, 256, false, true>(g, stream);
        if (g.m <= 40)
            return launch<1, 48, 1, 1, 3, 256, false, true>(g, stream);
        return launch<1, 128, 1, 1, 2, 512, false, true>(g, stream);
    }
    if (g.m <= 16)
        return launch<2, 32, 1, 1, 3, 256, false, true>(g, stream);
    if (g.m <= 48)
        return launch<2, 64, 1, 1, 3, 256, false, true>(g, stream);
    if (g.m <= 160)
        return launch<2, 160, 1, 1, 3, 512, false, true>(g, stream);
    if (g.m == 287)
        return launch<2, 160, 2, 1, 2, 512, false, true>(g, stream);
    return launch<2, 256, 2, 1, 2, 512, false, true>(g, stream);
}
