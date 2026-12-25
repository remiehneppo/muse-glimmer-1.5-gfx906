#pragma once
#include "hip_bench.hpp"
#include "norm_case.hpp"

using namespace muse;
namespace {
template <bool Max> __device__ float reduce(float *shared, float value) {
    unsigned t = threadIdx.x;
    shared[t] = value;
    __syncthreads();
    for (unsigned d = threads / 2; d; d /= 2) {
        if (t < d)
            shared[t] = Max ? fmaxf(shared[t], shared[t + d]) : shared[t] + shared[t + d];
        __syncthreads();
    }
    float result = shared[0];
    __syncthreads();
    return result;
}

enum Stage { Norm, Quant, Fused };
template <Stage stage>
__global__ void process(const float *x, const float *w, unsigned k, float eps, bool centered,
                        float *y, float *scale, int8_t *codes, int32_t *sums) {
    __shared__ float shared[threads];
    unsigned t = threadIdx.x;
    float peak = 0;
    if constexpr (stage != Quant) {
        float sum = 0;
        for (unsigned i = t; i < k; i += threads)
            sum += x[i] * x[i];
        float denom = sqrtf(reduce<false>(shared, sum) / k + eps);
        for (unsigned i = t; i < k; i += threads) {
            float z = (x[i] / denom) * (centered ? 1.f + w[i] : w[i]);
            y[i] = z;
            peak = fmaxf(peak, fabsf(z));
        }
    } else {
        for (unsigned i = t; i < k; i += threads)
            peak = fmaxf(peak, fabsf(y[i]));
    }
    if constexpr (stage != Norm) {
        float sx = a8_scale(reduce<true>(shared, peak));
        if (!t)
            *scale = sx;
        unsigned lane = t % 64;
        for (unsigned g = t / 64; g < k / 256; g += threads / 64) {
            int sum = 0;
            for (unsigned j = 0; j < 256; j += 64) {
                unsigned i = 256 * g + j + lane;
                codes[i] = a8_code(y[i], sx);
                sum += codes[i];
            }
            for (unsigned d = 32; d; d /= 2)
                sum += __shfl_down(sum, d, 64);
            if (!lane)
                sums[g] = sum;
        }
    }
}
} // namespace
