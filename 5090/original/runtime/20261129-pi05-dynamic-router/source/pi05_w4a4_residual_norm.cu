// W4A4 residual/AdaRMS consumer with the incumbent BF16 and row-scale boundaries.
#include "common.cuh"
#include "fp4/nvfp4_skinny_common.cuh"

namespace {
using bf2 = __nv_bfloat162;
using flash_rt::nvfp4_skinny::act_scale_code;
using flash_rt::nvfp4_skinny::e2m1x4;
using flash_rt::nvfp4_skinny::launch_ex;
using flash_rt::nvfp4_skinny::pdl_prologue;
using flash_rt::nvfp4_skinny::ue4m3_value;

constexpr int rows = 10;
constexpr int dim = 1024;

// A lane owns one BF16 pair. Eight adjacent lanes share an NVFP4 block scale.
__device__ void quant_pair(float2 x, uint8_t* packet, uint8_t* scale, int lane) {
    float peak = fmaxf(fabsf(x.x), fabsf(x.y));
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 4));
    const uint8_t code = act_scale_code(peak * (1.f / 6.f));
    const float local = ue4m3_value(code);
    const float inv = local > 0.f ? 1.f / local : 0.f;
    const float next_x = __shfl_xor_sync(0xffffffffu, x.x, 1);
    const float next_y = __shfl_xor_sync(0xffffffffu, x.y, 1);
    if ((lane & 1) == 0) {
        *reinterpret_cast<uint16_t*>(packet + lane) = e2m1x4(x.x*inv, x.y*inv, next_x*inv, next_y*inv);
    }
    if ((lane & 7) == 0) scale[lane / 8] = code;
}

template<int Splits, bool FP8 = false>
__global__ void w4_residual_ada_pack(const float2* partials, const float* source_scale, const float* weight_scale,
                                    bf2* residual, bf2* gate, const bf2* weight, const bf2* mod,
                                    uint8_t* packet, uint8_t* local, float* row_scale, float eps) {
    const int tid = threadIdx.x, row = blockIdx.x, base = row * dim / 2;
    constexpr int pairs = dim / 2;
    const bf2* style = mod + row * 3 * pairs;
    float2 w[2], s[2], h[2];
    bf2 next_gate[2];
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int id = tid + half * 256;
        w[half] = __bfloat1622float2(weight[id]);
        s[half] = __bfloat1622float2(style[id]);
        h[half] = __bfloat1622float2(style[pairs + id]);
        next_gate[half] = style[2*pairs + id];
    }
    pdl_prologue();

    const float alpha = *source_scale * *weight_scale;
    float2 kept[2];
    float sq = 0.f;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int id = base + tid + half * 256;
        float2 sum = {0.f, 0.f};
        #pragma unroll
        for (int split = 0; split < Splits; ++split) {
            const float2 part = partials[split * rows * pairs + id];
            sum.x += part.x;
            sum.y += part.y;
        }
        const float2 value = __bfloat1622float2(__floats2bfloat162_rn(sum.x * alpha, sum.y * alpha));
        const float2 old = __bfloat1622float2(residual[id]), g = __bfloat1622float2(gate[id]);
        const bf2 updated = __floats2bfloat162_rn(old.x + value.x * g.x, old.y + value.y * g.y);
        residual[id] = updated;
        gate[id] = next_gate[half];
        kept[half] = __bfloat1622float2(updated);
        sq += kept[half].x * kept[half].x + kept[half].y * kept[half].y;
    }
    __shared__ float sum_scratch[8], max_scratch[8];
    const float rms = rsqrtf(block_reduce_sum(sq, sum_scratch) / dim + eps);
    float2 norm[2];
    float peak = 0.f;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const float x = kept[half].x * rms * w[half].x;
        const float y = kept[half].y * rms * w[half].y;
        norm[half] = __bfloat1622float2(__floats2bfloat162_rn(x*(1.f+s[half].x)+h[half].x,
                                                            y*(1.f+s[half].y)+h[half].y));
        peak = fmaxf(peak, fmaxf(fabsf(norm[half].x), fabsf(norm[half].y)));
    }
    const float scale = fmaxf(block_reduce_max(peak, max_scratch) / (FP8 ? 448.f : 2688.f), 1.e-12f);
    if (tid == 0) row_scale[row] = scale;
    const float inv = 1.f / scale;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const float2 x = {norm[half].x * inv, norm[half].y * inv};
        if constexpr (FP8) {
            uint16_t code;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(code) : "f"(x.x), "f"(x.y));
            reinterpret_cast<uint16_t*>(packet)[base + half * 256 + tid] = code;
        } else {
            quant_pair(x, packet + base + half * 256, local + row * (dim/16) + half * 32, tid);
        }
    }
}
}  // namespace

extern "C" int pi05_w4_residual_norm(const float2* parts, const float* a, const float* w, bf2* residual,
                                     bf2* gate, const bf2* norm_weight, const bf2* style, uint8_t* packet,
                                     uint8_t* local, float* row_scale, int splits, float eps, cudaStream_t stream) {
    const void* kernel;
    if (splits == 4) kernel = reinterpret_cast<const void*>(w4_residual_ada_pack<4>);
    else if (splits == 8) kernel = reinterpret_cast<const void*>(w4_residual_ada_pack<8>);
    else return cudaErrorInvalidValue;
    return launch_ex(kernel, dim3(rows), dim3(256), stream, true, parts, a, w, residual, gate, norm_weight,
                     style, packet, local, row_scale, eps);
}

extern "C" int pi05_fp8_residual_norm(const float2* parts, const float* a, const float* w, bf2* residual,
                                      bf2* gate, const bf2* norm_weight, const bf2* style, uint8_t* packet,
                                      uint8_t* local, float* row_scale, int splits, float eps, cudaStream_t stream) {
    const void* kernel;
    if (splits == 4) kernel = reinterpret_cast<const void*>(w4_residual_ada_pack<4, true>);
    else if (splits == 8) kernel = reinterpret_cast<const void*>(w4_residual_ada_pack<8, true>);
    else return cudaErrorInvalidValue;
    return launch_ex(kernel, dim3(rows), dim3(256), stream, true, parts, a, w, residual, gate, norm_weight,
                     style, packet, local, row_scale, eps);
}
