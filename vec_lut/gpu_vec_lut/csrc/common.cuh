#pragma once
// Header-free device helpers work in both NVRTC and nvcc.
__device__ __forceinline__ int pow3(int g) {
    return g == 3 ? 27 : (g == 4 ? 81 : 243);
}
__device__ __forceinline__ float signed_add(float sum, float x, int digit) {
    return digit == 0 ? sum - x : (digit == 2 ? sum + x : sum);
}
