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
        *out_id = s_id[0];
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

    // Load up to 16 elements per thread into registers when gridDim=64 (202048 / (64*256) = 12.33 <= 16).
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
