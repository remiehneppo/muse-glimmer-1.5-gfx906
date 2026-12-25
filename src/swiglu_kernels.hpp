#pragma once
#include "hip_bench.hpp"
#include "swiglu.hpp"

using namespace muse;
namespace {
__device__ float block_peak(float x) {
    __shared__ float values[threads];
    unsigned t = threadIdx.x;
    values[t] = x;
    __syncthreads();
    for (unsigned d = threads / 2; d; d /= 2) {
        if (t < d) values[t] = fmaxf(values[t], values[t + d]);
        __syncthreads();
    }
    return values[0];
}

enum SwiStage { WriteZ, ReadPeak, Both };
template <SwiStage stage>
__global__ void activate(const float *pairs, float *z, float *peaks) {
    unsigned i = blockIdx.x * threads + threadIdx.x;
    float value;
    if constexpr (stage == ReadPeak) value = z[i];
    else {
        value = swiglu(pairs[2 * i], pairs[2 * i + 1]);
        z[i] = value;
    }
    if constexpr (stage != WriteZ) {
        float peak = block_peak(fabsf(value));
        if (!threadIdx.x) peaks[blockIdx.x] = peak;
    }
}

// Stream ordering makes all 78 peaks visible. Each group computes the same sx.
__global__ void down_a8(const float *z, const float *peaks, float *sx, int8_t *codes, int32_t *sums) {
    unsigned t = threadIdx.x, i = blockIdx.x * threads + t;
    float scale = a8_scale(block_peak(t < tiles ? peaks[t] : 0.f));
    if (!i) *sx = scale;
    int code = a8_code(z[i], scale);
    codes[i] = code;
    __shared__ int partial[threads];
    partial[t] = code;
    __syncthreads();
    for (unsigned d = threads / 2; d; d /= 2) {
        if (t < d) partial[t] += partial[t + d];
        __syncthreads();
    }
    if (!t) sums[blockIdx.x] = partial[0];
}
} // namespace
