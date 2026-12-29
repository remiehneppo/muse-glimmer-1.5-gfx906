#pragma once
#include "a8.hpp"
#include "swiglu_op.hpp"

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

} // namespace muse
#endif
