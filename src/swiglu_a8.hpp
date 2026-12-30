#pragma once
#include "a8.hpp"
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace muse {
#ifdef __HIP__
__host__ __device__
#endif
inline float swiglu(float gate, float up) {
    float sigmoid = expf(-(fmaxf(0.f, -gate) + log1pf(expf(-fabsf(gate)))));
    return (gate * sigmoid) * up;
}
} // namespace muse

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
namespace muse {

// Batched paired SwiGLU + A8 quantization + INT32 group sums in a single launch.
// Reads interleaved gate_up [M, 2*K] where pairs are (gate[i], up[i]) at 2*i, 2*i+1.
// Writes z_out [M, K], scales [M], codes [M, K], sums [M, K/256].
// Grid: (M,), Block: 256 threads.
template <bool Precomputed = false>
__global__ void batched_swiglu_a8(const float *gate_up, int m, int k, float *z_out, float *scales,
                                  int8_t *codes, int32_t *sums) {
    int tok = blockIdx.x;
    int t = threadIdx.x;
    if (tok >= m || t >= 256)
        return;

    const float *gu_row = Precomputed ? nullptr : gate_up + size_t(tok) * (size_t(k) * 2);
    float *z_row = z_out + size_t(tok) * k;
    int8_t *c_row = codes + size_t(tok) * k;
    int groups = k / 256;
    int32_t *s_row = sums + size_t(tok) * groups;

    __shared__ float shared[256];
    float peak = 0.0f;
    for (int i = t; i < k; i += 256) {
        float val;
        if constexpr (Precomputed) {
            val = z_row[i];
        } else {
            val = swiglu(gu_row[2 * i], gu_row[2 * i + 1]);
            z_row[i] = val;
        }
        peak = fmaxf(peak, fabsf(val));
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
            int8_t q = a8_code(z_row[i], sx);
            c_row[i] = q;
            sum += int(q);
        }
        for (int d = 32; d > 0; d >>= 1)
            sum += __shfl_down(sum, d, 64);
        if (lane == 0)
            s_row[g] = sum;
    }
}

// Multi-block SwiGLU stage 1: computes SwiGLU values [M, K] and per-256-group peak |z| [M, K/256].
// Grid: (K/256, M), Block: 256 threads.
__global__ void batched_swiglu_stage1(const float *gate_up, int k, float *z_out, float *peaks) {
    int g = blockIdx.x;
    int tok = blockIdx.y;
    int t = threadIdx.x;
    int groups = k / 256;
    if (g >= groups || t >= 256)
        return;

    int col = g * 256 + t;
    const float *gu_row = gate_up + size_t(tok) * (size_t(k) * 2);
    float val = swiglu(gu_row[2 * col], gu_row[2 * col + 1]);
    z_out[size_t(tok) * k + col] = val;

    float v = fabsf(val);
    for (int d = 32; d > 0; d >>= 1)
        v = fmaxf(v, __shfl_down(v, d, 64));
    __shared__ float wave_max[4];
    if ((t % 64) == 0)
        wave_max[t / 64] = v;
    __syncthreads();
    if (t == 0) {
        float m_peak = fmaxf(fmaxf(wave_max[0], wave_max[1]), fmaxf(wave_max[2], wave_max[3]));
        peaks[size_t(tok) * groups + g] = m_peak;
    }
}

// Multi-block SwiGLU A8 stage 2: reduces group peaks -> A8 scale, quantizes z_out -> codes & sums.
// Grid: (K/256, M), Block: 256 threads (supports groups <= 256, e.g., 78 for FfnHidden=19968).
__global__ void batched_swiglu_a8_stage2(const float *z_out, const float *peaks, int k,
                                         float *scales, int8_t *codes, int32_t *sums) {
    int g = blockIdx.x;
    int tok = blockIdx.y;
    int t = threadIdx.x;
    int groups = k / 256;
    if (g >= groups || t >= 256)
        return;

    float p = (t < groups) ? peaks[size_t(tok) * groups + t] : 0.0f;
    for (int d = 32; d > 0; d >>= 1)
        p = fmaxf(p, __shfl_down(p, d, 64));
    __shared__ float wave_max[4];
    if ((t % 64) == 0)
        wave_max[t / 64] = p;
    __syncthreads();
    if (t == 0) {
        float m_peak = fmaxf(fmaxf(wave_max[0], wave_max[1]), fmaxf(wave_max[2], wave_max[3]));
        float sx_val = a8_scale(m_peak);
        wave_max[0] = sx_val;
        if (g == 0)
            scales[tok] = sx_val;
    }
    __syncthreads();
    float sx = wave_max[0];

    int col = g * 256 + t;
    int8_t q = a8_code(z_out[size_t(tok) * k + col], sx);
    codes[size_t(tok) * k + col] = q;

    int sum = int(q);
    for (int d = 32; d > 0; d >>= 1)
        sum += __shfl_down(sum, d, 64);
    __shared__ int32_t wave_sum[4];
    if ((t % 64) == 0)
        wave_sum[t / 64] = sum;
    __syncthreads();
    if (t == 0)
        sums[size_t(tok) * groups + g] = wave_sum[0] + wave_sum[1] + wave_sum[2] + wave_sum[3];
}

inline void launch_swiglu_a8(hipStream_t stream, const float *gate_up, int m, int k,
                             float *z, float *peaks, float *sx, int8_t *codes, int32_t *sums) {
    if (k <= 0 || (k % 256) != 0 || (k / 256) > 256)
        throw std::invalid_argument("launch_swiglu_a8 requires positive k <= 65536 divisible by 256");
    dim3 grid(k / 256, m);
    hipLaunchKernelGGL(batched_swiglu_stage1, grid, 256, 0, stream, gate_up, k, z, peaks);
    hipLaunchKernelGGL(batched_swiglu_a8_stage2, grid, 256, 0, stream, z, peaks, k, sx, codes, sums);
}

inline void launch_swiglu_a8_policy(hipStream_t stream, const float *gate_up, int m, int k,
                                    bool use_fused, float *z, float *peaks, float *sx,
                                    int8_t *codes, int32_t *sums) {
    if (use_fused && m <= 16) {
        launch_swiglu_a8(stream, gate_up, m, k, z, peaks, sx, codes, sums);
    } else {
        hipLaunchKernelGGL(batched_swiglu_a8<false>, dim3(m), dim3(256), 0, stream, gate_up, m, k,
                           z, sx, codes, sums);
    }
}

} // namespace muse
#endif
