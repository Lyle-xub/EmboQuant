#define THOR_GROOT_MSE_HW 1
#include "groot_action_online.cu"

namespace {
template<int Depth, typename Layout>
__device__ void fill_native_packet(const unsigned* planes, const __nv_bfloat16* scales,
    const __nv_bfloat16* centers, uint2* output, uint8_t* sfb, int count, int cols, Layout layout) {
    for (int i = int(blockIdx.x * blockDim.x + threadIdx.x); i < count; i += int(gridDim.x * blockDim.x)) {
        const float scale = __bfloat162float(scales[i / 8]);
        const float center = __bfloat162float(centers[i / 8]);
        uint8_t encoded_scale;
        if constexpr (Depth == 1) {
            output[i] = groot_online::pack_w2<false>(planes[i], scale, center, encoded_scale);
        } else {
            float v[16];
            groot_online::decode<Depth>(planes, i, count, scale, center, v);
            float peak = 0.f;
            #pragma unroll
            for (int j=0;j<16;++j) peak = fmaxf(peak, fabsf(v[j]));
            const __nv_fp8_e4m3 factor(fmaxf(peak / 6.f, 1.e-12f));
            encoded_scale = factor.__x;
            output[i] = groot_online::quantize_values(v, factor);
        }
        sfb[layout(i / cols, (i % cols) * 16, 0)] = encoded_scale;
    }
}

template<typename Layout>
__global__ void cogact_live_nvfp4_selected_weight(const unsigned* planes, const __nv_bfloat16* scales,
    const __nv_bfloat16* centers, const int* bits, const int* old, uint2* output, uint8_t* sfb,
    int* executed, int* changed, int count, int cols, Layout layout) {
    const int width = *bits;
    const bool refresh = !old || *old != width;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *changed = int(refresh);
        *executed = width;
    }
    if (!refresh) return;
    switch (width) {
        case 2: fill_native_packet<1>(planes,scales,centers,output,sfb,count,cols,layout); break;
        case 4: fill_native_packet<2>(planes,scales,centers,output,sfb,count,cols,layout); break;
        case 6: fill_native_packet<3>(planes,scales,centers,output,sfb,count,cols,layout); break;
        case 8: fill_native_packet<4>(planes,scales,centers,output,sfb,count,cols,layout); break;
        default: asm("trap;"); break;
    }
}

__global__ void publish(const int* bits, int* previous) { *previous = *bits; }
}

extern "C" int live_nvfp4_pack(const unsigned* words, const __nv_bfloat16* scales,
    const __nv_bfloat16* centers, const int* bits, int* previous, uint2* packed, uint8_t* sfb,
    int* executed, int* changed, int n, int k, cudaStream_t stream) {
    if (!words || !scales || !centers || !bits || !packed || !sfb || !executed || !changed
            || n <= 0 || k <= 0 || n % 128 || k % 128) return cudaErrorInvalidValue;
    using Config = cutlass::detail::Sm1xxBlockScaledConfig<16>;
    auto layout = Config::tile_atom_to_shape_SFB(cute::make_shape(1,n,k,1));
    const int cols = k / 16, count = n * cols;
    const int requested = (count + 127) / 128;
    const int blocks = requested < 768 ? requested : 768;
    cogact_live_nvfp4_selected_weight<<<blocks,128,0,stream>>>(words,scales,centers,bits,previous,
        packed,sfb,executed,changed,count,cols,layout);
    if (previous) publish<<<1,1,0,stream>>>(bits,previous);
    return cudaPeekAtLastError();
}
