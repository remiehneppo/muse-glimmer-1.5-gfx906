#pragma once
#include <cmath>
#include <cstdint>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>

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

// GPU top-K (K <= 64) block reduction stage 1: Grid (NumBlocks <= 128), Block 256.
// Each block emits K descending candidates into out_vals/out_ids.
template <int MaxK>
__global__ void topk_stage1(const float *logits, int n, int top_k, float *out_vals,
                            int32_t *out_ids) {
    static_assert(MaxK <= 64);
    int tid = threadIdx.x;
    int stride = gridDim.x * 256;
    int start = int(blockIdx.x) * 256 + tid;

    // Load up to 16 elements per thread into registers when gridDim=64 (202048 / (64*256) = 12.33 <= 16).
    constexpr int MaxPerThread = 16;
    float t_vals[MaxPerThread];
    int32_t t_ids[MaxPerThread];
    int count = 0;
    for (int idx = start; idx < n && count < MaxPerThread; idx += stride) {
        float v = logits[idx];
        t_vals[count] = isfinite(v) ? v : -INFINITY;
        t_ids[count] = idx;
        ++count;
    }

    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];

    for (int r = 0; r < top_k; ++r) {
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
        if (best_loc >= 0 && t_ids[best_loc] == win_i) {
            t_vals[best_loc] = -INFINITY;
            t_ids[best_loc] = INT32_MAX;
        }
        __syncthreads();
    }
}

// Stage 2: 1 workgroup (256 threads) reduces `num_blocks * top_k` candidates -> final top_k,
// applies temperature, softmax, top_p nucleus cutoff, advances xorshift64* RNG on GPU, and writes 1 token ID.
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
        float v = cand_vals[idx];
        t_vals[count][tid] = isfinite(v) ? v : -FLT_MAX;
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
        if (top_ids[0] == INT32_MAX || !isfinite(top_vals[0])) {
            *out_id = 0;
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
// Uses existing scratch (64 block maxes + 64*128=8192 hist bins <= 16384 floats).
constexpr int kFullVocabBlocks = 64;
constexpr int kFullVocabBins = 128;
constexpr float kFullVocabBinWidth = 0.125f;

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
__global__ void full_vocab_hist_stage1(const float *__restrict__ logits, int n, float temp,
                                       const float *__restrict__ block_max,
                                       float *__restrict__ hist_out) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    __shared__ float sh_hist[kFullVocabBins];
    __shared__ float s_bmax[kFullVocabBlocks];
    if (tid < kFullVocabBins)
        sh_hist[tid] = 0.0f;
    if (tid < kFullVocabBlocks)
        s_bmax[tid] = block_max[tid];
    __syncthreads();

    float max_v = -INFINITY;
    for (int i = 0; i < kFullVocabBlocks; ++i)
        max_v = fmaxf(max_v, s_bmax[i]);

    float inv_t = 1.0f / temp;
    float inv_bw = 1.0f / kFullVocabBinWidth;
    if (isfinite(max_v)) {
        int stride = kFullVocabBlocks * 256;
        for (int idx = bid * 256 + tid; idx < n; idx += stride) {
            float v = logits[idx];
            if (!isfinite(v))
                continue;
            float z = (max_v - v) * inv_t;
            int bin = int(z * inv_bw);
            if (bin < 0)
                bin = 0;
            else if (bin >= kFullVocabBins)
                bin = kFullVocabBins - 1;
            float p = expf(-z);
            atomicAdd(&sh_hist[bin], p);
        }
    }
    __syncthreads();
    if (tid < kFullVocabBins)
        hist_out[bid * kFullVocabBins + tid] = sh_hist[tid];
}

__launch_bounds__(256)
__global__ void full_vocab_pick_stage2(const float *__restrict__ logits, int n, float temp,
                                       float top_p, const float *__restrict__ block_max,
                                       const int32_t *__restrict__ block_argmax,
                                       const float *__restrict__ hist_in,
                                       uint64_t *__restrict__ rng_state,
                                       int32_t *__restrict__ out_id) {
    int tid = threadIdx.x;
    __shared__ float s_total_bin[kFullVocabBins];
    __shared__ float s_blk_mass[kFullVocabBlocks];
    __shared__ float s_pref[256];
    __shared__ float s_max_v;
    __shared__ int32_t s_argmax;
    __shared__ int s_cut_bin;
    __shared__ int s_win_blk;
    __shared__ float s_rem_target;
    __shared__ int32_t s_win_tid;
    __shared__ float s_win_prev;

    if (tid < kFullVocabBins) {
        float acc = 0.0f;
        for (int b = 0; b < kFullVocabBlocks; ++b)
            acc += hist_in[b * kFullVocabBins + tid];
        s_total_bin[tid] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        float max_v = -INFINITY;
        int32_t argmax_id = INT32_MAX;
        for (int b = 0; b < kFullVocabBlocks; ++b) {
            float bv = block_max[b];
            int32_t bi = block_argmax[b];
            if (bv > max_v || (bv == max_v && bi < argmax_id)) {
                max_v = bv;
                argmax_id = bi;
            }
        }
        s_max_v = max_v;
        s_argmax = (argmax_id >= 0 && argmax_id != INT32_MAX) ? argmax_id : 0;
        float total_mass = 0.0f;
        for (int i = 0; i < kFullVocabBins; ++i)
            total_mass += s_total_bin[i];
        int cut = kFullVocabBins - 1;
        float kept = total_mass;
        if (top_p < 1.0f && total_mass > 0.0f) {
            float thr = top_p * total_mass;
            float cum = 0.0f;
            for (int i = 0; i < kFullVocabBins; ++i) {
                cum += s_total_bin[i];
                if (cum >= thr) {
                    cut = i;
                    kept = cum;
                    break;
                }
            }
        }
        s_cut_bin = cut;
        uint64_t s = *rng_state;
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        *rng_state = s;
        uint64_t rnd = s * 0x2545F4914F6CDD1DULL;
        double u = double(rnd >> 11) * (1.0 / double(1ULL << 53));
        s_rem_target = float(u * double(kept));
    }
    __syncthreads();

    if (!isfinite(s_max_v)) {
        if (tid == 0)
            *out_id = 0;
        return;
    }

    int cut_bin = s_cut_bin;
    if (tid < kFullVocabBlocks) {
        float acc = 0.0f;
        for (int i = 0; i <= cut_bin; ++i)
            acc += hist_in[tid * kFullVocabBins + i];
        s_blk_mass[tid] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        float target = s_rem_target;
        float acc = 0.0f;
        int win = kFullVocabBlocks - 1;
        for (int b = 0; b < kFullVocabBlocks; ++b) {
            if (acc + s_blk_mass[b] >= target && s_blk_mass[b] > 0.0f) {
                win = b;
                break;
            }
            acc += s_blk_mass[b];
        }
        s_win_blk = win;
        s_rem_target = fmaxf(0.0f, target - acc);
    }
    __syncthreads();

    int win_blk = s_win_blk;
    float max_v = s_max_v;
    float inv_t = 1.0f / temp;
    float inv_bw = 1.0f / kFullVocabBinWidth;
    int stride = kFullVocabBlocks * 256;
    float my_mass = 0.0f;
    for (int idx = win_blk * 256 + tid; idx < n; idx += stride) {
        float v = logits[idx];
        if (!isfinite(v))
            continue;
        float z = (max_v - v) * inv_t;
        int bin = int(z * inv_bw);
        if (bin < 0)
            bin = 0;
        else if (bin >= kFullVocabBins)
            bin = kFullVocabBins - 1;
        if (bin <= cut_bin)
            my_mass += expf(-z);
    }
    s_pref[tid] = my_mass;
    __syncthreads();

    if (tid == 0) {
        float target = s_rem_target;
        float acc = 0.0f;
        int win_t = -1;
        float prev = 0.0f;
        for (int t = 0; t < 256; ++t) {
            if (s_pref[t] > 0.0f) {
                if (acc + s_pref[t] >= target) {
                    win_t = t;
                    prev = acc;
                    break;
                }
                acc += s_pref[t];
            }
        }
        s_win_tid = win_t;
        s_win_prev = prev;
        if (win_t < 0)
            *out_id = s_argmax;
    }
    __syncthreads();

    if (tid == s_win_tid) {
        float target = s_rem_target;
        float acc = s_win_prev;
        int32_t chosen = s_argmax;
        for (int idx = win_blk * 256 + tid; idx < n; idx += stride) {
            float v = logits[idx];
            if (!isfinite(v))
                continue;
            float z = (max_v - v) * inv_t;
            int bin = int(z * inv_bw);
            if (bin < 0)
                bin = 0;
            else if (bin >= kFullVocabBins)
                bin = kFullVocabBins - 1;
            if (bin <= cut_bin) {
                float p = expf(-z);
                if (acc + p >= target) {
                    chosen = idx;
                    break;
                }
                acc += p;
            }
        }
        *out_id = chosen;
    }
}

} // namespace muse

#endif // __HIPCC__
