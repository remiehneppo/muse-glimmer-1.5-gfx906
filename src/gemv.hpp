#pragma once
#include "bench_input.hpp"
#include "group_dot.hpp"
#include "gemv_lanes.hpp"
#include "pipeline.hpp"
#include <hip/hip_runtime.h>

namespace muse {
__device__ inline float rounded(float v) {
    unsigned b = __float_as_uint(v);
    return __uint_as_float((b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u);
}

__device__ inline int group_dot(uint32_t word, const uint32_t *a) {
    int dot = lane_dot(word, a[0], a[1]);
    for (int d = 16; d; d /= 2)
        dot += __shfl_down(dot, d, 32);
    return dot;
}

// Verify the eight-column products before any cross-lane additions.
__global__ void audit_local(const uint32_t *codes, const uint32_t *a, unsigned row_words,
                            unsigned count, int32_t *out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        unsigned base = (i % row_words) * 2;
        out[i] = lane_dot(codes[i], a[base], a[base + 1]);
    }
}

// Same row, group and lane assignments as GEMV. Only run outside timed loops.
__global__ void audit_dots(const uint32_t *codes, const uint32_t *a, int groups, int32_t *out) {
    unsigned lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
    for (int g = 0; g < groups; ++g) {
        unsigned j = row * groups + g;
        int dot = group_dot(codes[j * 32 + lane], a + g * 64 + lane * 2);
        if (!lane)
            out[j] = dot;
    }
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

// One 32-lane subgroup per row. Preserve grouped FP32 addition order.
template <unsigned Groups, unsigned Unroll, unsigned Prefetch>
__global__ void pipeline_gemv(const uint32_t *codes, const Params *params, const uint32_t *a,
                              const int32_t *sums, float sx, float *out) {
    struct Tile {
        uint32_t word, a0, a1;
        Params params;
        int32_t sum;
    };
    unsigned lane = threadIdx.x % 32;
    unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
    float total = 0;
    auto load = [&](unsigned g) {
        unsigned j = row * Groups + g, base = g * 64 + lane * 2;
        return Tile{codes[j * 32 + lane], a[base], a[base + 1], params[j], sums[g]};
    };
    auto consume = [&](unsigned, Tile tile) {
        int dot = lane_dot(tile.word, tile.a0, tile.a1);
        for (int d = 16; d; d /= 2)
            dot += __shfl_down(dot, d, 32);
        if (!lane)
            total += (dot + tile.sum * float(tile.params.offset)) * float(tile.params.scale);
    };
    pipeline<Groups, Unroll, Prefetch>(load, consume);
    if (!lane)
        out[row] = total * sx;
}

// Four rows per block. Every lane in a half wave owns eight adjacent columns.
template <Mode mode>
__device__ __forceinline__ float gemv_row(const uint32_t *codes, const Params *params, const uint32_t *a,
                     const int32_t *sums, float sx, int groups) {
    unsigned lane = threadIdx.x % 32, slot = threadIdx.x / 32, row = blockIdx.x * 4 + slot;
    __shared__ float lut[4][16];
    float total = 0;
    for (int g = 0; g < groups; ++g) {
        unsigned j = row * groups + g;
        float s = params[j].scale, o = params[j].offset;
        uint32_t w = codes[j * 32 + lane];
        unsigned base = g * 64 + lane * 2;
        if constexpr (mode == GroupedRow) {
            total += s * lane_dot(w, a[base], a[base + 1]);
            if (lane == unsigned(g) % 32)
                total += (s * o) * sums[g];
        } else if constexpr (mode == Grouped) {
            int dot = group_dot(w, a + base);
            if (!lane)
                total += (dot + sums[g] * o) * s;
        } else {
            if constexpr (mode == Lut) {
                if (lane < 16)
                    lut[slot][lane] = rounded((lane + o) * s);
                __syncthreads();
            }
            float sum = 0;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                unsigned x = a[base + half];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    int q = (w >> (b * 8 + half * 4)) & 15;
                    float weight = mode == Lut ? lut[slot][q] : rounded((q + o) * s);
                    sum += weight * int8_t(x >> (8 * b));
                }
            }
            if constexpr (mode == Lut)
                __syncthreads();
            for (int d = 16; d; d /= 2)
                sum += __shfl_down(sum, d, 32);
            if (!lane)
                total += sum;
        }
    }
    if constexpr (mode == GroupedRow)
        for (int d = 16; d; d /= 2)
            total += __shfl_down(total, d, 32);
    return total * sx;
}

template <Mode mode>
__global__ void gemv(const uint32_t *codes, const Params *params, const uint32_t *a,
                     const int32_t *sums, float sx, int groups, float *out) {
    float value = gemv_row<mode>(codes, params, a, sums, sx, groups);
    if (threadIdx.x % 32 == 0)
        out[blockIdx.x * 4 + threadIdx.x / 32] = value;
}
} // namespace muse
