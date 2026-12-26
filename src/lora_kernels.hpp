#pragma once
#include <cmath>
#include <cstdint>
#include <stdexcept>

#ifdef __HIPCC__
#include "bench_input.hpp"
#include "lm_head_kernels.hpp"
#endif

namespace muse {

// Exact FP32 effective scale matching tools/adapters.py::coefficient.
inline float lora_effective_scale(float alpha, int rank, float strength) {
    if (rank <= 0)
        throw std::invalid_argument("invalid LoRA rank");
    if (!std::isfinite(alpha) || !std::isfinite(strength))
        throw std::invalid_argument("non-finite LoRA scale");
    double res = (alpha != 0.0f) ? (double(strength) * double(alpha) / double(rank))
                                 : double(strength);
    float f = float(res);
    if (!std::isfinite(f))
        throw std::invalid_argument("LoRA scale overflow");
    return f;
}

#ifdef __HIPCC__

// Decode W4 embedding row, add optional FP32 embedding LoRA delta `scale * (a[id] @ b_T)`,
// then apply unweighted RMSNorm (`eps = 1e-5`) -> FP32 `out[tok, 0..k-1]`.
// `embed_b_t` is pre-transposed `[rank, k]` for coalesced thread loads. Grid: (M,), Block: 256.
__launch_bounds__(256)
__global__ void embed_lookup_lora_norm(const uint32_t *codes, const Params *params,
                                       const int32_t *ids, const float *embed_a,
                                       const float *embed_b_t, int rank, float scale, int m,
                                       int k, float *out) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    if (tok >= m)
        return;
    int id = ids[tok];
    int groups = k / 256;
    float *dst = out + size_t(tok) * k;

    const float *a_row = embed_a + size_t(id) * size_t(rank);
    float sq = 0.0f;
    for (int g = 0; g < groups; ++g) {
        int col = g * 256 + tid;
        size_t j = size_t(id) * groups + g;
        float s = float(params[j].scale);
        float o = float(params[j].offset);
        int w_idx = tid / 8;
        int sub = tid % 8;
        uint32_t word = codes[j * 32 + w_idx];
        int q = (word >> (8 * (sub % 4) + 4 * (sub / 4))) & 15;
        float val = lm_round_bf16((q + o) * s);
        float delta = 0.0f;
        for (int r = 0; r < rank; ++r)
            delta = fmaf(a_row[r], embed_b_t[size_t(r) * k + col], delta);
        val += delta * scale;
        dst[col] = val;
        sq = fmaf(val, val, sq);
    }

    __shared__ float wave_sq[4];
    for (int d = 32; d; d >>= 1)
        sq += __shfl_down(sq, d, 64);
    if ((tid % 64) == 0)
        wave_sq[tid / 64] = sq;
    __syncthreads();

    float total_sq = (tid < 4) ? wave_sq[tid] : 0.0f;
    if (tid < 64) {
        total_sq += __shfl_down(total_sq, 2, 64);
        total_sq += __shfl_down(total_sq, 1, 64);
        if (tid == 0)
            wave_sq[0] = rsqrtf(total_sq / float(k) + 1e-5f);
    }
    __syncthreads();

    float inv_rms = wave_sq[0];
    for (int g = 0; g < groups; ++g)
        dst[g * 256 + tid] *= inv_rms;
}

// Project FP32 activation `x [M, K]` through LoRA matrix `A [rank, K]` -> `low [M, rank]`.
// Reads `x` once using float4 across all `rank <= 8` rows. Grid: (M,), Block: 256.
// Requires `K` divisible by 1024 (`o_proj`: 4096, `down_proj`: 19968).
template <int MaxRank = 8>
__launch_bounds__(256)
__global__ void lora_a_proj_kernel(const float *x, const float *a, float *low, unsigned m,
                                   unsigned k, int rank) {
    unsigned tok = blockIdx.x;
    unsigned tid = threadIdx.x;
    if (tok >= m)
        return;

    unsigned k4 = k >> 2;
    const float4 *xv4 = reinterpret_cast<const float4 *>(x + size_t(tok) * k);
    float acc[MaxRank];
#pragma unroll
    for (int r = 0; r < MaxRank; ++r)
        acc[r] = 0.0f;

    for (unsigned c = tid; c < k4; c += 256u) {
        float4 xv = xv4[c];
        for (int r = 0; r < rank; ++r) {
            float4 av = reinterpret_cast<const float4 *>(a + size_t(r) * k)[c];
            acc[r] = fmaf(xv.x, av.x, acc[r]);
            acc[r] = fmaf(xv.y, av.y, acc[r]);
            acc[r] = fmaf(xv.z, av.z, acc[r]);
            acc[r] = fmaf(xv.w, av.w, acc[r]);
        }
    }

    __shared__ float wave_sums[MaxRank][4];
    int wave = int(tid >> 6);
    int lane = int(tid & 63);
    for (int r = 0; r < rank; ++r) {
        float s = acc[r];
        for (int d = 32; d; d >>= 1)
            s += __shfl_down(s, d, 64);
        if (lane == 0)
            wave_sums[r][wave] = s;
    }
    __syncthreads();

    if (tid < unsigned(rank)) {
        float total = wave_sums[tid][0] + wave_sums[tid][1] + wave_sums[tid][2] + wave_sums[tid][3];
        low[size_t(tok) * unsigned(rank) + tid] = total;
    }
}

// Add `scale * (low [M, rank] @ B_T [rank, N])` in-place to FP32 `out [M, N]`.
// `b_t` is pre-transposed `[rank, N]` for coalesced loads. Grid: (ceil(N/256), M), Block: 256.
__launch_bounds__(256)
__global__ void lora_b_add_kernel(const float *low, const float *b_t, float *out, unsigned m,
                                  unsigned n, int rank, float scale) {
    unsigned col = blockIdx.x * 256u + threadIdx.x;
    unsigned tok = blockIdx.y;
    if (tok >= m || col >= n)
        return;

    const float *lr = low + size_t(tok) * unsigned(rank);
    float delta = 0.0f;
    for (int r = 0; r < rank; ++r)
        delta = fmaf(lr[r], b_t[size_t(r) * n + col], delta);
    out[size_t(tok) * n + col] = fmaf(delta, scale, out[size_t(tok) * n + col]);
}

#endif // __HIPCC__

} // namespace muse
