#pragma once
#include "device_scale.hpp"
#include "hip_bench.hpp"
#include "gate_up.hpp"
#include <sstream>

using namespace muse;

namespace {
__device__ float bf16_weight(unsigned q, Params p) {
    unsigned bits = __float_as_uint((q + float(p.offset)) * float(p.scale));
    return __uint_as_float((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000u);
}

// Keep the same input layout and output positions for one and two launches.
template <Mode mode, unsigned Branches, class Scale>
__global__ void project_pair(const uint32_t *codes, const Params *params, const uint32_t *a,
                             const int32_t *sums, Scale sx, unsigned groups, unsigned pairs,
                             unsigned first, float *out) {
    unsigned pair = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (pair >= pairs) return;
    float total[Branches]{};
    for (unsigned g = 0; g < groups; ++g) {
        unsigned i = 64 * g + 2 * lane;
        uint32_t x0 = a[i], x1 = a[i + 1];
        #pragma unroll
        for (unsigned b = 0; b < Branches; ++b) {
            unsigned j = (2 * pair + first + b) * groups + g;
            auto p = params[j];
            uint32_t word = codes[32 * j + lane];
            if constexpr (mode == Grouped) {
                int dot = lane_dot(word, x0, x1);
                for (int d = 16; d; d /= 2) dot += __shfl_down(dot, d, 32);
                total[b] += (dot + sums[g] * float(p.offset)) * float(p.scale);
            } else {
                float value = 0, entry = 0;
                if constexpr (mode == Lut) entry = bf16_weight(lane & 15, p);
                #pragma unroll
                for (unsigned c = 0; c < 8; ++c) {
                    unsigned q = (word >> (8 * (c % 4) + 4 * (c / 4))) & 15;
                    float w = mode == Lut ? __shfl(entry, int(q), 32) : bf16_weight(q, p);
                    value += w * int8_t((c < 4 ? x0 : x1) >> (8 * (c % 4)));
                }
                for (int d = 16; d; d /= 2) value += __shfl_down(value, d, 32);
                total[b] += value;
            }
        }
    }
    if (!lane)
        for (unsigned b = 0; b < Branches; ++b)
            out[2 * pair + first + b] = total[b] * read_scale(sx);
}
} // namespace
