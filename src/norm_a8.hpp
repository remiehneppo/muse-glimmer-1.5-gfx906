#pragma once
#include "a8.hpp"
#include <cmath>
#include <cstdint>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>

namespace muse {

// Fused batched RMSNorm + A8 quantization + INT32 group sums.
// Grid: (M,), Block: 256 threads. K must be a multiple of 256.
// y [M, K], scales [M], codes [M, K], sums [M, K/256].
__global__ void batched_rmsnorm_a8(const float *x, const float *w, int m, int k, float eps,
                                   bool centered, float *y, float *scales, int8_t *codes,
                                   int32_t *sums) {
    int tok = blockIdx.x;
    int t = threadIdx.x;
    if (tok >= m || t >= 256)
        return;

    const float *x_row = x + size_t(tok) * k;
    float *y_row = y + size_t(tok) * k;
    int8_t *c_row = codes + size_t(tok) * k;
    int groups = k / 256;
    int32_t *s_row = sums + size_t(tok) * groups;

    __shared__ float shared[256];

    float sum_sq = 0.0f;
    for (int i = t; i < k; i += 256) {
        float v = x_row[i];
        sum_sq += v * v;
    }
    shared[t] = sum_sq;
    __syncthreads();
    for (int d = 128; d > 0; d >>= 1) {
        if (t < d)
            shared[t] += shared[t + d];
        __syncthreads();
    }
    float denom = sqrtf(shared[0] / float(k) + eps);
    __syncthreads();

    float peak = 0.0f;
    for (int i = t; i < k; i += 256) {
        float mult = w ? (centered ? (1.0f + w[i]) : w[i]) : 1.0f;
        float z = (x_row[i] / denom) * mult;
        y_row[i] = z;
        peak = fmaxf(peak, fabsf(z));
    }
    shared[t] = peak;
    __syncthreads();
    for (int d = 128; d > 0; d >>= 1) {
        if (t < d)
            shared[t] = fmaxf(shared[t], shared[t + d]);
        __syncthreads();
    }
    float sx = a8_scale(shared[0]);
    if (t == 0)
        scales[tok] = sx;
    __syncthreads();

    int lane = t % 64;
    for (int g = t / 64; g < groups; g += 4) {
        int sum = 0;
        for (int j = 0; j < 256; j += 64) {
            int i = g * 256 + j + lane;
            int8_t q = a8_code(y_row[i], sx);
            c_row[i] = q;
            sum += int(q);
        }
        for (int d = 32; d > 0; d >>= 1)
            sum += __shfl_down(sum, d, 64);
        if (lane == 0)
            s_row[g] = sum;
    }
}

// Batched post-norm + residual add: residual[tok, i] += rmsnorm(in[tok, i], w, eps, centered).
// Grid: (M,), Block: 256 threads.
__global__ void batched_post_norm_residual(const float *in, const float *w, float *residual, int m,
                                           int k, float eps, bool centered) {
    int tok = blockIdx.x;
    int t = threadIdx.x;
    if (tok >= m || t >= 256)
        return;

    const float *in_row = in + size_t(tok) * k;
    float *res_row = residual + size_t(tok) * k;

    __shared__ float shared[256];
    float sum_sq = 0.0f;
    for (int i = t; i < k; i += 256) {
        float v = in_row[i];
        sum_sq += v * v;
    }
    shared[t] = sum_sq;
    __syncthreads();
    for (int d = 128; d > 0; d >>= 1) {
        if (t < d)
            shared[t] += shared[t + d];
        __syncthreads();
    }
    float denom = sqrtf(shared[0] / float(k) + eps);
    __syncthreads();

    for (int i = t; i < k; i += 256) {
        float mult = centered ? (1.0f + w[i]) : w[i];
        res_row[i] += (in_row[i] / denom) * mult;
    }
}

// Fused post-norm + residual add + next pre-norm + A8 quantization for K = 6656 (26 groups).
// Preserves exact scalar sum_sq reduction order `for (i = t; i < 6656; i += 256)` for both norms.
constexpr int kNormThreads = 1024;
__launch_bounds__(kNormThreads) __global__ void batched_post_norm_res_pre_norm_a8(
    const float *__restrict__ in, const float *__restrict__ post_w, float *__restrict__ residual,
    const float *__restrict__ pre_w, int m, float post_eps, float pre_eps, bool pre_centered,
    float *scales, int8_t *codes, int32_t *sums) {
    constexpr int B = kNormThreads;
    constexpr int k = 6656, groups = 26, n = (k + B - 1) / B;
    int t = threadIdx.x, tok = blockIdx.x;
    if (tok >= m)
        return;
    in += size_t(tok) * k;
    residual += size_t(tok) * k;
    codes += size_t(tok) * k;
    sums += size_t(tok) * groups;
    // Use 1024 threads for all elementwise work. Keep the original 256
    // chains of 26 squares, then the same 128, 64, ..., 1 reduction tree.
    __shared__ float s[k];
    __shared__ float part[256];
    __shared__ float denom;
    float reg[n] = {}, r[n] = {}, pw[n] = {}, mult[n] = {};
#pragma unroll
    for (int j = 0; j < n; j++) {
        int i = j * B + t;
        if (i < k) {
            reg[j] = in[i];
            s[i] = reg[j] * reg[j];
            r[j] = residual[i];
            pw[j] = 1.f + post_w[i];
            mult[j] = pre_centered ? 1.f + pre_w[i] : pre_w[i];
        }
    }
#pragma unroll
    for (int pass = 0; pass < 2; pass++) {
        __syncthreads();
        if (t < 256) {
            float sum = 0;
#pragma unroll
            for (int i = 0; i < groups; i++)
                sum += s[i * 256 + t];
            part[t] = sum;
        }
        __syncthreads();
        if (t < 64) {
            float v = (part[t] + part[t + 128]) + (part[t + 64] + part[t + 192]);
#pragma unroll
            for (int d = 32; d > 0; d >>= 1)
                v += __shfl_down(v, d, 64);
            if (t == 0)
                denom = sqrtf(v / float(k) + (pass == 0 ? post_eps : pre_eps));
        }
        __syncthreads();
        float d = denom;
#pragma unroll
        for (int j = 0; j < n; j++) {
            int i = j * B + t;
            if (i < k) {
                if (pass == 0) {
                    reg[j] = r[j] + (reg[j] / d) * pw[j];
                    residual[i] = reg[j];
                    s[i] = reg[j] * reg[j];
                } else
                    reg[j] = (reg[j] / d) * mult[j];
            }
        }
    }
    float peak = 0;
#pragma unroll
    for (int j = 0; j < n; j++)
        peak = fmaxf(peak, fabsf(reg[j]));
    for (int d = 32; d > 0; d >>= 1)
        peak = fmaxf(peak, __shfl_down(peak, d, 64));
    if (t % 64 == 0)
        part[t / 64] = peak;
    __syncthreads();
    peak = t % 64 < B / 64 ? part[t % 64] : 0;
    for (int d = B / 128; d > 0; d >>= 1)
        peak = fmaxf(peak, __shfl_down(peak, d, 64));
    float sx = a8_scale(__shfl(peak, 0, 64));
    if (t == 0)
        scales[tok] = sx;
    // Reuse the square buffer for packed bytes. One wave sums one group,
    // with four signed bytes per lane and no intermediate cross-wave sums.
    auto tmp = reinterpret_cast<int8_t *>(s);
#pragma unroll
    for (int j = 0; j < n; j++) {
        int i = j * B + t;
        if (i < k) {
            int8_t q = a8_code(reg[j], sx);
            tmp[i] = q;
            codes[i] = q;
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = t; i < k / 4; i += B) {
        int v;
        __builtin_memcpy(&v, tmp + i * 4, 4);
        int sum = __builtin_amdgcn_sdot4(v, 0x01010101, 0, false);
#pragma unroll
        for (int d = 32; d > 0; d >>= 1)
            sum += __shfl_down(sum, d, 64);
        if (t % 64 == 0)
            sums[i / 64] = sum;
    }
}

} // namespace muse

#endif // __HIPCC__
