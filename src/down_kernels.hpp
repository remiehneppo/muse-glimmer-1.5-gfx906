#pragma once
#include "device_scale.hpp"
#include "hip_bench.hpp"
#include "down_case.hpp"
#include "gemv.hpp"

using namespace muse;
namespace {
template <Mode mode, class Scale>
__global__ void down_partial(const uint32_t *codes, const Params *params, const uint32_t *a,
                             const int32_t *sums, Scale sx, float *down, float *partial) {
    __shared__ float squares[4];
    float v = gemv_row<mode>(codes, params, a, sums, read_scale(sx), 78);
    unsigned slot = threadIdx.x / 32;
    if (threadIdx.x % 32 == 0) {
        down[blockIdx.x * 4 + slot] = v;
        squares[slot] = v * v;
    }
    __syncthreads();
    if (!threadIdx.x)
        partial[blockIdx.x] = squares[0] + squares[1] + squares[2] + squares[3];
}

__global__ void separate_partial(const float *down, float *partial) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= partials) return;
    float sum = 0;
    for (unsigned i = 4 * j; i < 4 * j + 4; ++i) sum += down[i] * down[i];
    partial[j] = sum;
}

// One workgroup consumes all partials after the preceding launch completes.
__global__ void post_norm(const float *down, const float *partial, const float *weight,
                          const float *residual, float *mean, float *norm, float *out) {
    __shared__ float sums[post_threads];
    unsigned t = threadIdx.x;
    float sum = 0;
    for (unsigned i = t; i < partials; i += post_threads) sum += partial[i];
    sums[t] = sum;
    __syncthreads();
    for (unsigned d = post_threads / 2; d; d /= 2) {
        if (t < d) sums[t] += sums[t + d];
        __syncthreads();
    }
    float ms = sums[0] / hidden;
    if (!t) *mean = ms;
    float denom = sqrtf(ms + post_eps);
    for (unsigned i = t; i < hidden; i += post_threads) {
        float v = (down[i] / denom) * (1.f + weight[i]);
        norm[i] = v;
        out[i] = residual[i] + v;
    }
}
} // namespace
