#pragma once
#include "bench_input.hpp"
#include "group_dot.hpp"
#include "gemv_lanes.hpp"
#include <hip/hip_runtime.h>

namespace muse {

__device__ inline int group_dot(uint32_t word, const uint32_t *a) {
    int dot = lane_dot(word, a[0], a[1]);
    for (int d = 16; d; d /= 2)
        dot += __shfl_down(dot, d, 32);
    return dot;
}

// All five supported shapes have an even group count and rows divisible by 16.
template <unsigned Lanes, unsigned Groups>
__global__ void tiled_gemv(const uint32_t *codes, const Params *params, const uint32_t *a,
                           const int32_t *sums, float sx, float *out) {
    constexpr unsigned subgroup = Lanes < 32 ? Lanes : 32;
    constexpr unsigned width = 32 / subgroup, step = Lanes / subgroup;
    static_assert(Groups % step == 0);
    unsigned lane = threadIdx.x % Lanes;
    unsigned row = blockIdx.x * (blockDim.x / Lanes) + threadIdx.x / Lanes;
    float total = 0;
#pragma clang loop unroll(disable)
    for (unsigned g = 0; g < Groups; g += step) {
        unsigned group = g + lane / subgroup;
        unsigned word = g * 32 + lane * width;
        int dot = packed_dot<Lanes>(codes + row * Groups * 32 + word, a + 2 * word);
        for (unsigned d = subgroup / 2; d; d /= 2)
            dot += __shfl_down(dot, d, subgroup);
        auto p = params[row * Groups + group];
        float value = (dot + sums[group] * float(p.offset)) * float(p.scale);
        // Broadcast before branching so that lane 32 participates.
        float second = 0;
        if constexpr (step == 2)
            second = __shfl(value, 32, 64);
        if (!lane) {
            total += value;
            if constexpr (step == 2)
                total += second;
        }
    }
    if (!lane)
        out[row] = total * sx;
}

// Grouped W4A8 GEMV row (four rows per block, 32 lanes per half-wave, 8 cols/lane).
__device__ __forceinline__ float gemv_row(const uint32_t *codes, const Params *params,
                                          const uint32_t *a, const int32_t *sums, float sx,
                                          int groups) {
    unsigned lane = threadIdx.x % 32, slot = threadIdx.x / 32, row = blockIdx.x * 4 + slot;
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
                     const int32_t *sums, float sx, int groups, float *out) {
    float value = gemv_row(codes, params, a, sums, sx, groups);
    if (threadIdx.x % 32 == 0)
        out[blockIdx.x * 4 + threadIdx.x / 32] = value;
}

} // namespace muse
