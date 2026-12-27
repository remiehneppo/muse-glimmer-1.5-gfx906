#pragma once
#include "a8.hpp"
#include "attention_kernels.hpp"
#include "lm_head_kernels.hpp"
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

// Attention output is exactly 16 groups of 256 values. One wave owns
// each group and each lane keeps four values across the peak reduction.
constexpr int kAttentionA8Threads = 1024;
__device__ inline void store_attention_a8(const float (&v)[4], float *scales, int8_t *codes,
                                          int32_t *sums) {
    int t = threadIdx.x;
    int lane = t % 64;
    int i = blockIdx.x * kAttentionA8Threads + t;
    float peak = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int d = 32; d; d >>= 1)
        peak = fmaxf(peak, __shfl_down(peak, d, 64));
    __shared__ float peaks[16];
    if (!lane)
        peaks[t / 64] = peak;
    __syncthreads();
    peak = lane < 16 ? peaks[lane] : 0.0f;
#pragma unroll
    for (int d = 8; d; d >>= 1)
        peak = fmaxf(peak, __shfl_down(peak, d, 64));
    float sx = a8_scale(__shfl(peak, 0, 64));
    if (!t)
        scales[blockIdx.x] = sx;
    int8_t q[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        q[j] = a8_code(v[j], sx);
    int pack;
    __builtin_memcpy(&pack, q, sizeof(pack));
    __builtin_memcpy(codes + 4 * i, &pack, sizeof(pack));
    int sum = __builtin_amdgcn_sdot4(pack, 0x01010101, 0, false);
#pragma unroll
    for (int d = 32; d; d >>= 1)
        sum += __shfl_down(sum, d, 64);
    if (!lane)
        sums[i / 64] = sum;
}

__global__ void attention_a8(const float *x, float *scales, int8_t *codes, int32_t *sums) {
    int t = threadIdx.x;
    int i = blockIdx.x * kAttentionA8Threads + t;
    float v[4];
    __builtin_memcpy(v, __builtin_assume_aligned(x + 4 * i, 16), sizeof(v));
    store_attention_a8(v, scales, codes, sums);
}

// Each half-wave owns one head. Accumulate the splits in the same order
// as attention_splitk_reduce and quantize without a global FP32 round trip.
constexpr int kFusedSplits = 4;
__global__ __launch_bounds__(kAttentionA8Threads) void attention_reduce_a8(
    const float *partial_m, const float *partial_l, const float *partial_o, const float *qkvg,
    float *scales, int8_t *codes, int32_t *sums) {
    constexpr int splits = kFusedSplits;
    static_assert(kHeadDim == 32 * 4 && kNumQHeads == kAttentionA8Threads / 32);
    int t = threadIdx.x;
    int tok = blockIdx.x;
    int base = (tok * kNumQHeads + t / 32) * splits;
    int j = (t % 32) * 4;
    float peak = -INFINITY;
#pragma unroll
    for (int s = 0; s < splits; ++s)
        peak = fmaxf(peak, partial_m[base + s]);

    float v[4] = {};
    float length = 0;
#pragma unroll
    for (int s = 0; s < splits; ++s) {
        float w = expf(partial_m[base + s] - peak);
        length += partial_l[base + s] * w;
        const float *src = partial_o + (base + s) * kHeadDim + j;
        float part[4];
        __builtin_memcpy(part, __builtin_assume_aligned(src, 16), sizeof(part));
#pragma unroll
        for (int c = 0; c < 4; ++c)
            v[c] += part[c] * w;
    }
    float inv = length > 0 ? 1.f / length : 0.f;
    const float *gate = qkvg + tok * kQkvgCols + kQkvgCols - kNumQHeads * kHeadDim + 4 * t;
#pragma unroll
    for (int c = 0; c < 4; ++c)
        v[c] = (v[c] * inv) * (1.f / (1.f + expf(-gate[c])));
    store_attention_a8(v, scales, codes, sums);
}

// Batched paired SwiGLU + A8 quantization + INT32 group sums in a single launch.
// Reads interleaved gate_up [M, 2*K] where pairs are (gate[i], up[i]) at 2*i, 2*i+1.
// Writes z_out [M, K], scales [M], codes [M, K], sums [M, K/256].
// Grid: (M,), Block: 256 threads.
__global__ void batched_swiglu_a8(const float *gate_up, int m, int k, float *z_out, float *scales,
                                  int8_t *codes, int32_t *sums) {
    int tok = blockIdx.x;
    int t = threadIdx.x;
    if (tok >= m || t >= 256)
        return;

    const float *gu_row = gate_up + size_t(tok) * (size_t(k) * 2);
    float *z_row = z_out + size_t(tok) * k;
    int8_t *c_row = codes + size_t(tok) * k;
    int groups = k / 256;
    int32_t *s_row = sums + size_t(tok) * groups;

    __shared__ float shared[256];
    float peak = 0.0f;
    for (int i = t; i < k; i += 256) {
        float g = gu_row[2 * i];
        float u = gu_row[2 * i + 1];
        float sig = expf(-(fmaxf(0.0f, -g) + log1pf(expf(-fabsf(g)))));
        float val = (g * sig) * u;
        z_row[i] = val;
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
    float g_val = gu_row[2 * col];
    float u_val = gu_row[2 * col + 1];
    float sig = expf(-(fmaxf(0.0f, -g_val) + log1pf(expf(-fabsf(g_val)))));
    float val = (g_val * sig) * u_val;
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
    dim3 grid(k / 256, m);
    hipLaunchKernelGGL(batched_swiglu_stage1, grid, 256, 0, stream, gate_up, k, z, peaks);
    hipLaunchKernelGGL(batched_swiglu_a8_stage2, grid, 256, 0, stream, z, peaks, k, sx, codes, sums);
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
    in += tok * k;
    residual += tok * k;
    codes += tok * k;
    sums += tok * groups;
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

// Device-side decode epilogue: increments device position and sets next token ID without host copy.
__global__ void decode_step_epilogue(int32_t *d_pos, int32_t *d_decode_tok,
                                     const int32_t *d_out_id, int32_t *mapped_token) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_pos += 1;
        *d_decode_tok = *d_out_id;
        *mapped_token = *d_out_id;
    }
}

// Stage 1 argmax over [n] FP32 logits: Grid ((n + 255)/256), Block 256.
// Tie-break: smallest token ID wins.
__global__ void logits_argmax_stage1(const float *logits, int n, float *block_vals,
                                     int32_t *block_ids) {
    int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    int tid = threadIdx.x;

    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    s_val[tid] = (idx < n) ? logits[idx] : -INFINITY;
    s_id[tid] = (idx < n) ? idx : INT32_MAX;
    __syncthreads();

    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) {
            float ov = s_val[tid + step];
            int32_t oi = s_id[tid + step];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_id[tid])) {
                s_val[tid] = ov;
                s_id[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_vals[blockIdx.x] = s_val[0];
        block_ids[blockIdx.x] = s_id[0];
    }
}

// GPU top-K (K <= 64) block reduction stage 1: Grid (NumBlocks <= 128), Block 256.
// Each block emits K descending candidates into out_vals/out_ids.
template <int MaxK>
__global__ void topk_stage1(const float *logits, int n, int top_k, float *out_vals,
                            int32_t *out_ids) {
    static_assert(MaxK <= 64);
    int tid = threadIdx.x;
    int stride = gridDim.x * 256;
    int start = int(blockIdx.x) * 256 + tid;

    // Each thread maintains 1 top candidate? No, K=64 across 256 threads:
    // Use shared iterative max extraction? Better: each thread keeps top 2? Even simpler:
    // To keep exactness and zero register pressure: reduce max across block `top_k` times, or
    // each thread scans its slice and maintains top-K in local? No, 128 blocks * 256 threads = 32768 threads,
    // each thread only checks ~7 elements! If each block scans its elements in shared memory of 256,
    // finding top_k <= 64 via iterative block argmax over block's elements would miss if a block has >1 winner.
    // Instead: each thread maintains top-4? What if all 64 winners are in one block?
    // Clean exact solution: 64 iterations of block argmax ONLY works if we mask out winners, which is O(K * N/grid) = 64 * 7 = 448 ops total!
    //Wait: if blockDim=256 and gridDim=64, each block covers 202048/64 = 3157 elements!
    // Doing K=64 rounds of shared argmax over 3157 elements is only 12 iterations per round, super fast (<40 us)!
    // Even simpler: keep a bitmask or per-thread register array of the ~13 values per thread (`float vals[14]; int ids[14]`)!
    // Let's do: load up to 16 elements per thread into registers when gridDim=64 (202048 / (64*256) = 12.33 <= 16)!
    constexpr int MaxPerThread = 16;
    float t_vals[MaxPerThread];
    int32_t t_ids[MaxPerThread];
    int count = 0;
    for (int idx = start; idx < n && count < MaxPerThread; idx += stride) {
        t_vals[count] = logits[idx];
        t_ids[count] = idx;
        ++count;
    }

    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];

    for (int r = 0; r < top_k; ++r) {
        // Find local best in this thread's remaining elements
        int best_loc = -1;
        float bv = -INFINITY;
        int32_t bi = INT32_MAX;
        for (int c = 0; c < count; ++c) {
            if (t_vals[c] > bv || (t_vals[c] == bv && t_ids[c] < bi)) {
                bv = t_vals[c];
                bi = t_ids[c];
                best_loc = c;
            }
        }
        s_val[tid] = bv;
        s_id[tid] = bi;
        __syncthreads();

        for (int step = 128; step > 0; step >>= 1) {
            if (tid < step) {
                float ov = s_val[tid + step];
                int32_t oi = s_id[tid + step];
                if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_id[tid])) {
                    s_val[tid] = ov;
                    s_id[tid] = oi;
                }
            }
            __syncthreads();
        }
        float win_v = s_val[0];
        int32_t win_i = s_id[0];
        if (tid == 0) {
            out_vals[int(blockIdx.x) * top_k + r] = win_v;
            out_ids[int(blockIdx.x) * top_k + r] = win_i;
        }
        if (best_loc >= 0 && t_ids[best_loc] == win_i)
            t_vals[best_loc] = -INFINITY;
        __syncthreads();
    }
}

// Stage 2: 1 workgroup (256 threads) reduces `num_blocks * top_k` candidates -> final top_k,
// applies temperature, softmax, top_p nucleus cutoff, advances xorshift64* RNG on GPU, and writes 1 token ID!
__global__ void topk_topp_sample_stage2(const float *cand_vals, const int32_t *cand_ids,
                                        int total_cands, int top_k, float temp, float top_p,
                                        uint64_t *rng_state, int32_t *out_id) {
    int tid = threadIdx.x;
    // Stage 1 emits <= 64 blocks x 64 candidates. Keep dynamically
    // indexed slots in LDS, coalesced across the 256 threads.
    constexpr int kMaxPerThread = 64 * 64 / 256;
    __shared__ float t_vals[kMaxPerThread][256];
    __shared__ int32_t t_ids[kMaxPerThread][256];
    int count = 0;
    for (int idx = tid; idx < total_cands && count < kMaxPerThread; idx += 256) {
        t_vals[count][tid] = cand_vals[idx];
        t_ids[count][tid] = cand_ids[idx];
        ++count;
    }

    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    __shared__ float top_vals[64];
    __shared__ int32_t top_ids[64];

    for (int r = 0; r < top_k; ++r) {
        int best_loc = -1;
        float bv = -INFINITY;
        int32_t bi = INT32_MAX;
        for (int c = 0; c < count; ++c) {
            if (t_vals[c][tid] > bv || (t_vals[c][tid] == bv && t_ids[c][tid] < bi)) {
                bv = t_vals[c][tid];
                bi = t_ids[c][tid];
                best_loc = c;
            }
        }
        s_val[tid] = bv;
        s_id[tid] = bi;
        __syncthreads();
        for (int step = 128; step > 0; step >>= 1) {
            if (tid < step) {
                float ov = s_val[tid + step];
                int32_t oi = s_id[tid + step];
                if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_id[tid])) {
                    s_val[tid] = ov;
                    s_id[tid] = oi;
                }
            }
            __syncthreads();
        }
        float win_v = s_val[0];
        int32_t win_i = s_id[0];
        if (tid == 0) {
            top_vals[r] = win_v;
            top_ids[r] = win_i;
        }
        if (best_loc >= 0 && t_ids[best_loc][tid] == win_i)
            t_vals[best_loc][tid] = -INFINITY;
        __syncthreads();
    }

    if (tid == 0) {
        float max_v = top_vals[0];
        float sum_e = 0.0f;
        for (int r = 0; r < top_k; ++r) {
            if (top_vals[r] == -INFINITY) {
                top_vals[r] = 0.0f;
                continue;
            }
            float p = expf((top_vals[r] - max_v) / temp);
            top_vals[r] = p;
            sum_e += p;
        }
        float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 1.0f;
        int keep = top_k;
        float kept_sum = 0.0f;
        for (int r = 0; r < top_k; ++r) {
            float p = top_vals[r] * inv_sum;
            top_vals[r] = p;
            kept_sum += p;
            if (kept_sum >= top_p) {
                keep = r + 1;
                break;
            }
        }
        // Advance xorshift64* RNG state on GPU -> uniform u in [0, 1)
        uint64_t s = *rng_state;
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        *rng_state = s;
        uint64_t rnd = s * 0x2545F4914F6CDD1DULL;
        double u = double(rnd >> 11) * (1.0 / double(1ULL << 53));
        double target = u * double(kept_sum);
        double cum = 0.0;
        int32_t chosen = top_ids[0];
        for (int r = 0; r < keep; ++r) {
            cum += double(top_vals[r]);
            if (cum >= target) {
                chosen = top_ids[r];
                break;
            }
        }
        *out_id = chosen;
    }
}

} // namespace muse

#endif // __HIPCC__
