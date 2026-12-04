#include "emboquant/runtime_api.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
// The LIBERO checkpoint center-crops floor(.95 * 256) pixels and uses
// OpenCV INTER_AREA to enlarge the crop. Each destination pixel then
// overlaps at most two source cells per axis.
struct AreaTap {
    int lo, hi, weight;
};

__device__ AreaTap area_tap(int dst) {
    constexpr int crop = 243, side = 256, offset = (side - crop) / 2;
    int lo = dst * crop / side;
    int remainder = max(0, (dst + 1) * crop - (lo + 1) * side);
    int weight = (remainder * 2048 + crop / 2) / crop;
    return {offset + lo, offset + min(lo + 1, crop - 1), weight};
}

__global__ void pack_libero_pixels(const uint8_t *__restrict__ raw, __nv_bfloat16 *__restrict__ out) {
    int patch = blockIdx.x, channel = blockIdx.y, view = blockIdx.z, xy = threadIdx.x;
    // Qwen orders patches by the merged 8x8 grid, then by the 2x2 subpatch.
    int x = (patch / 4 % 8 * 2 + patch % 2) * 16 + xy % 16;
    int y = (patch / 32 * 2 + patch / 2 % 2) * 16 + xy / 16;
    auto u = area_tap(x);
    auto v = area_tap(y);
    raw += view * 256 * 256 * 3 + channel;
    int top = raw[(v.lo * 256 + u.lo) * 3] * (2048 - u.weight)
            + raw[(v.lo * 256 + u.hi) * 3] * u.weight;
    int bot = raw[(v.hi * 256 + u.lo) * 3] * (2048 - u.weight)
            + raw[(v.hi * 256 + u.hi) * 3] * u.weight;
    // Match the uint8 INTER_AREA horizontal and vertical integer shifts.
    int a = ((top >> 4) * (2048 - v.weight)) >> 16;
    int b = ((bot >> 4) * v.weight) >> 16;
    int pixel = (a + b + 2) >> 2;
    auto normalized = __float2bfloat16_rn((float(pixel) - 127.5f) / 127.5f);
    int i = ((view * 256 + patch) * 6 + channel * 2) * 256 + xy;
    out[i] = normalized;
    out[i + 256] = normalized; // A still image fills both temporal positions.
}
} // namespace

extern "C" int ms_groot_pixels(const void *in, void *out, void *stream) {
    if (!in || !out)
        return cudaErrorInvalidValue;
    pack_libero_pixels<<<dim3(256, 3, 2), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t *>(in), static_cast<__nv_bfloat16 *>(out));
    return cudaGetLastError();
}
