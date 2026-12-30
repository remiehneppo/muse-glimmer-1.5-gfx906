#pragma once
#include "w4_layout.hpp"
#include <hip/hip_runtime.h>

namespace muse {

__device__ inline int group_dot(uint32_t word, const uint32_t *a) {
    int dot = lane_dot(word, a[0], a[1]);
    for (int d = 16; d; d /= 2)
        dot += __shfl_down(dot, d, 32);
    return dot;
}

// Grouped W4A8 GEMV row (four rows per block, 32 lanes per half-wave, 8 cols/lane).
__device__ __forceinline__ float gemv_row(const uint32_t *codes, const Params *params,
                                          const uint32_t *a, const int32_t *sums, float sx,
                                          int groups, int n = -1) {
    unsigned lane = threadIdx.x % 32, slot = threadIdx.x / 32, row = blockIdx.x * 4 + slot;
    if (n >= 0 && int(row) >= n)
        return 0.f;
    float total = 0;
    for (int g = 0; g < groups; ++g) {
        unsigned j = row * groups + g;
        float s = params[j].scale, o = params[j].offset;
        uint32_t w = codes[j * 32 + lane];
        unsigned base = g * 64 + lane * 2;
        int dot = group_dot(w, a + base);
        if (!lane)
            total += (dot + sums[g] * o) * s;
    }
    return total * sx;
}

__global__ void gemv(const uint32_t *codes, const Params *params, const uint32_t *a,
                     const int32_t *sums, float sx, int groups, float *out, int n = -1) {
    unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
    if (n >= 0 && int(row) >= n)
        return;
    float value = gemv_row(codes, params, a, sums, sx, groups, n);
    if (threadIdx.x % 32 == 0)
        out[row] = value;
}

} // namespace muse
