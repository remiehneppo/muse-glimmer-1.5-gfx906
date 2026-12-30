#pragma once
#include <cfloat>
#include <cmath>
#include <cstdint>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#include "spec_sampling.hpp"
#include "lm_head_kernels.hpp"

namespace muse {

// Stage 2: single-workgroup (256 threads) global argmax over `num_blocks` partial winners.
// Writes a single int32_t token ID (4 bytes D2H!).
__global__ void greedy_stage2(const float *block_vals, const int32_t *block_ids, int num_blocks,
                              int32_t *out_id, float *out_val) {
    int tid = threadIdx.x;
    float bv = -INFINITY;
    int32_t bi = INT32_MAX;
    for (int i = tid; i < num_blocks; i += blockDim.x) {
        float v = block_vals[i];
        int32_t id = block_ids[i];
        if (!isfinite(v) && v != -INFINITY)
            v = -INFINITY;
        if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
        }
    }

    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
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
    if (tid == 0) {
        *out_id = (s_id[0] >= 0 && s_id[0] != INT32_MAX) ? s_id[0] : 0;
        if (out_val)
            *out_val = s_val[0];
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
    float raw_v = (idx < n) ? logits[idx] : -INFINITY;
    bool valid = (idx < n) && isfinite(raw_v);
    s_val[tid] = valid ? raw_v : -INFINITY;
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

// GPU top-K (K <= 64) block reduction stage 1: Grid (NumBlocks <= 64), Block 256.
// Each block emits K descending candidates into out_vals/out_ids.
template <int MaxK, bool ApplySoftcap = false>
__global__ void topk_stage1(const float *logits, int n, int top_k, float *out_vals,
                            int32_t *out_ids) {
    static_assert(MaxK <= 64);
    int tid = threadIdx.x;
    int stride = gridDim.x * 256;
    int start = int(blockIdx.x) * 256 + tid;

    logits += size_t(blockIdx.y) * n;
    out_vals += blockIdx.y * gridDim.x * top_k;
    out_ids += blockIdx.y * gridDim.x * top_k;
    // The 64-block grid needs at most 13 coalesced loads per lane.
    __shared__ float values[16][256];
    int count = 0;
    for (int idx = start; idx < n && count < 16; idx += stride) {
        float v = logits[idx];
        if constexpr (ApplySoftcap)
            v = softcap_logit(v);
        values[count++][tid] = isfinite(v) ? v : -INFINITY;
    }
    unsigned removed = 0;
    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];

    for (int r = 0; r < top_k; ++r) {
        int best_loc = -1;
        float bv = -INFINITY;
        int32_t bi = INT32_MAX;
        for (int c = 0; c < count; ++c) {
            float v = values[c][tid];
            if (!(removed & (1u << c)) && (best_loc < 0 || v > bv)) {
                bv = v;
                bi = start + c * stride;
                best_loc = c;
            }
        }
        int local_id = bi;
        for (int d = 32; d; d >>= 1) {
            float v = __shfl_down(bv, d, 64);
            int id = __shfl_down(bi, d, 64);
            if (v > bv || (v == bv && id < bi)) {
                bv = v;
                bi = id;
            }
        }
        if (!(tid & 63)) {
            s_val[tid >> 6] = bv;
            s_id[tid >> 6] = bi;
        }
        __syncthreads();
        float win_v = s_val[0];
        int win_i = s_id[0];
        for (int w = 1; w < 4; ++w) {
            if (s_val[w] > win_v || (s_val[w] == win_v && s_id[w] < win_i)) {
                win_v = s_val[w];
                win_i = s_id[w];
            }
        }
        if (tid == 0) {
            out_vals[int(blockIdx.x) * top_k + r] = win_v;
            out_ids[int(blockIdx.x) * top_k + r] = win_i;
        }
        if (best_loc >= 0 && local_id == win_i)
            removed |= 1u << best_loc;
        __syncthreads();
    }
}

// Stage 2: 1 workgroup (256 threads) reduces `num_blocks * top_k` candidates -> final top_k,
// applies temperature, softmax, top_p nucleus cutoff, advances xorshift64* RNG on GPU, and writes 1 token ID.
__global__ void topk_topp_sample_stage2(const float *cand_vals, const int32_t *cand_ids,
                                        int total_cands, int top_k, float temp, float top_p,
                                        uint64_t *rng_state, int32_t *out_id,
                                        SpecSamples *batch = nullptr) {
    int row = blockIdx.y;
    cand_vals += row * total_cands;
    cand_ids += row * total_cands;
    out_id += row;
    int tid = threadIdx.x;
    // Stage 1 emits <= 64 blocks x 64 candidates. Keep dynamically
    // indexed slots in LDS, coalesced across the 256 threads.
    constexpr int kMaxPerThread = 64 * 64 / 256;
    __shared__ float t_vals[kMaxPerThread][256];
    __shared__ int32_t t_ids[kMaxPerThread][256];
    int count = 0;
    for (int idx = tid; idx < total_cands && count < kMaxPerThread; idx += 256) {
        float v = cand_vals[idx];
        t_vals[count][tid] = isfinite(v) ? v : -INFINITY;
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
        if (best_loc >= 0 && t_ids[best_loc][tid] == win_i) {
            t_vals[best_loc][tid] = -INFINITY;
            t_ids[best_loc][tid] = INT32_MAX;
        }
        __syncthreads();
    }

    if (tid == 0) {
        auto write_fallback = [&](int32_t fallback_id) {
            if (batch) {
                auto &p = batch->p[row];
                p.ids[0] = fallback_id;
                p.mass[0] = 1.0;
                for (int i = 1; i < 64; ++i) {
                    p.ids[i] = -1;
                    p.mass[i] = 0.0;
                }
            }
        };
        if (top_ids[0] == INT32_MAX || !isfinite(top_vals[0])) {
            *out_id = 0;
            write_fallback(0);
            return;
        }
        float max_v = top_vals[0];
        float sum_e = 0.0f;
        int valid_k = 0;
        for (int r = 0; r < top_k; ++r) {
            if (top_ids[r] == INT32_MAX || !isfinite(top_vals[r])) {
                top_vals[r] = 0.0f;
                continue;
            }
            float p = expf((top_vals[r] - max_v) / temp);
            top_vals[r] = p;
            sum_e += p;
            valid_k = r + 1;
        }
        if (valid_k == 0 || !(sum_e > 0.0f)) {
            *out_id = (top_ids[0] >= 0 && top_ids[0] != INT32_MAX) ? top_ids[0] : 0;
            write_fallback(*out_id);
            return;
        }
        float inv_sum = 1.0f / sum_e;
        int keep = valid_k;
        float kept_sum = 0.0f;
        for (int r = 0; r < valid_k; ++r) {
            float p = top_vals[r] * inv_sum;
            top_vals[r] = p;
            kept_sum += p;
            if (kept_sum >= top_p) {
                keep = r + 1;
                break;
            }
        }
        double u;
        if (batch) {
            u = batch->target[row];
            auto &p = batch->p[row];
            // Match the scalar draw's FP32 cutoff and FP64 CDF, including
            // rounding residue assigned to the last retained token.
            double left = kept_sum;
            for (int r = 0; r < 64; ++r) {
                double mass = r >= keep ? 0. : r == keep - 1 ? left
                                                              : fmin(left, double(top_vals[r]));
                p.ids[r] = r < keep ? top_ids[r] : -1;
                p.mass[r] = mass / kept_sum;
                left -= mass;
            }
        } else {
            *rng_state = next_target_state(*rng_state);
            u = uniform53(*rng_state * 0x2545F4914F6CDD1DULL);
        }
        double target = u * double(kept_sum);
        double cum = 0.0;
        int32_t chosen = top_ids[keep - 1];
        for (int r = 0; r < keep; ++r) {
            cum += double(top_vals[r]);
            if (cum >= target) {
                chosen = top_ids[r];
                break;
            }
        }
        *out_id = (chosen >= 0 && chosen != INT32_MAX) ? chosen : 0;
    }
}

// --- HIP-Graph-capturable 3-kernel full-vocab temperature + top_p GPU sampler ---
constexpr int kFullVocabBlocks = 64;

__launch_bounds__(256)
__global__ void full_vocab_max_stage1(const float *__restrict__ logits, int n,
                                      float *__restrict__ block_max,
                                      int32_t *__restrict__ block_argmax) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int stride = kFullVocabBlocks * 256;
    float bv = -INFINITY;
    int32_t bi = INT32_MAX;
    for (int idx = bid * 256 + tid; idx < n; idx += stride) {
        float v = logits[idx];
        if (!isfinite(v))
            continue;
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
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
    if (tid == 0) {
        block_max[bid] = s_val[0];
        block_argmax[bid] = s_id[0];
    }
}

__launch_bounds__(256)
__global__ void full_vocab_weights(const float *logits, int n, float temp,
                                   const float *block_max, float *weights) {
    float peak = -INFINITY;
    for (int i = 0; i < kFullVocabBlocks; ++i)
        peak = fmaxf(peak, block_max[i]);
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += kFullVocabBlocks * 256)
        weights[i] = isfinite(logits[i]) ? expf((logits[i] - peak) / temp) : 0.f;
}

// Higher keys rank first. Canonicalize signed zero, then break ties by smaller ID.
__device__ inline uint64_t nucleus_key(float x, unsigned id) {
    unsigned bits = x == 0.f ? 0 : __float_as_uint(x);
    unsigned ordered = (bits >> 31) ? ~bits : bits ^ 0x80000000u;
    return (uint64_t(ordered) << 32) | ~id;
}

__device__ inline double nucleus_sum(double value, double *partial) {
    int t = threadIdx.x;
    partial[t] = value;
    __syncthreads();
    for (int stride = 128; stride; stride /= 2) {
        if (t < stride)
            partial[t] += partial[t + stride];
        __syncthreads();
    }
    double sum = partial[0];
    __syncthreads();
    return sum;
}

// Find the highest inclusive cutoff whose mass reaches P. All lanes visit
// the same radix bits and use a fixed reduction order, including under graph replay.
__launch_bounds__(256)
__global__ void full_vocab_pick_stage2(const float *logits, int n, float top_p,
                                       const float *weights, uint64_t *rng_state, int32_t *out_id) {
    int t = threadIdx.x;
    if (n <= 0) {
        if (t == 0)
            *out_id = 0;
        return;
    }
    __shared__ double partial[256];
    __shared__ double draw;
    __shared__ int winner;
    double mass = 0;
    for (int i = t; i < n; i += 256)
        mass += weights[i];
    double total = nucleus_sum(mass, partial);
    uint64_t cutoff = 0;
    if (top_p < 1.f && total > 0) {
        double threshold = top_p * total;
        // Leading one bits in ~id are common to every candidate.
        int id_bits = (n > 1) ? (32 - __clz(unsigned(n - 1))) : 0;
        for (int bit = 63; bit >= 0; --bit) {
            uint64_t trial = cutoff | (uint64_t(1) << bit);
            if (bit < 32 && bit >= id_bits) {
                cutoff = trial;
                continue;
            }
            double above = 0;
            for (int i = t; i < n; i += 256)
                if (nucleus_key(logits[i], i) >= trial)
                    above += weights[i];
            if (nucleus_sum(above, partial) >= threshold)
                cutoff = trial;
        }
    }
    mass = 0;
    for (int i = t; i < n; i += 256)
        if (nucleus_key(logits[i], i) >= cutoff)
            mass += weights[i];
    partial[t] = mass;
    __syncthreads();
    if (!t) {
        auto state = next_target_state(*rng_state);
        *rng_state = state;
        double kept = 0;
        for (int j = 0; j < 256; ++j)
            kept += partial[j];
        double u = uniform53(state * 0x2545F4914F6CDD1DULL) * kept;
        winner = -1;
        *out_id = 0;
        for (int j = 0; j < 256; ++j) {
            if (partial[j] > 0) {
                winner = j;
                draw = u;
                if (u < partial[j])
                    break;
                u -= partial[j];
            }
        }
    }
    __syncthreads();
    if (t == winner) {
        double remaining = draw;
        bool positive_draw = draw > 0.0;
        int selected = 0;
        for (int i = t; i < n; i += 256) {
            if (weights[i] > 0 && nucleus_key(logits[i], i) >= cutoff) {
                selected = i;
                remaining -= weights[i];
                if (remaining < 0.0 || (positive_draw && remaining <= 0.0))
                    break;
            }
        }
        *out_id = selected;
    }
}

} // namespace muse

#endif // __HIPCC__
