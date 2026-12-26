#pragma once
#include "bench_input.hpp"
#include "gemv_lanes.hpp"
#include "group_dot.hpp"
#include <cmath>
#include <cstdint>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>

namespace muse {

constexpr float kOutputMult = 0.19611613513818404f;
constexpr float kSoftcap = 20.0f;
constexpr float kSoftcapInv = kOutputMult / kSoftcap;

__device__ inline float softcap_logit(float raw) {
    return kSoftcap * tanhf(raw * kSoftcapInv);
}

__device__ inline float lm_round_bf16(float v) {
    unsigned b = __float_as_uint(v);
    return __uint_as_float((b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u);
}

// Decode a single embedding row from v1 W4 layout (BF16-rounded) and apply unweighted RMSNorm (eps=1e-5).
// Grid: (M,), Block: 256 threads (4 Wave64). K = 6656 (26 groups of 256).
__global__ void embed_lookup_norm(const uint32_t *codes, const Params *params, const int32_t *ids,
                                  int m, int k, float *out) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    if (tok >= m)
        return;
    int id = ids[tok];
    int groups = k / 256;
    float *dst = out + size_t(tok) * k;

    // Pass 1: decode W4 -> BF16-rounded FP32, store to out, accumulate sum of squares.
    float sq = 0.0f;
    for (int g = 0; g < groups; ++g) {
        size_t j = size_t(id) * groups + g;
        float s = float(params[j].scale);
        float o = float(params[j].offset);
        // tid in 0..255 maps to col = g*256 + tid; word = tid/8, sub = tid%8
        int w_idx = tid / 8;
        int sub = tid % 8;
        uint32_t word = codes[j * 32 + w_idx];
        int q = (word >> (8 * (sub % 4) + 4 * (sub / 4))) & 15;
        float val = lm_round_bf16((q + o) * s);
        dst[g * 256 + tid] = val;
        sq += val * val;
    }

    // Tree reduction across 256 threads (4 waves) in LDS.
    __shared__ float wave_sq[4];
    for (int d = 32; d; d /= 2)
        sq += __shfl_down(sq, d, 64);
    if ((tid % 64) == 0)
        wave_sq[tid / 64] = sq;
    __syncthreads();
    if (tid == 0)
        wave_sq[0] = rsqrtf((wave_sq[0] + wave_sq[1] + wave_sq[2] + wave_sq[3]) / float(k) + 1e-5f);
    __syncthreads();
    float inv_rms = wave_sq[0];

    // Pass 2: scale by inv_rms.
    for (int g = 0; g < groups; ++g)
        dst[g * 256 + tid] *= inv_rms;
}

// Apply output multiplier + softcap in-place to full logits [M, vocab].
__global__ void apply_softcap(float *logits, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        logits[i] = softcap_logit(logits[i]);
}

// Fused LM-head (M=1, K=6656, N=202048) + softcap + block-local greedy argmax.
// Tie-breaking rule: smallest token ID wins (strictly `val > best_val || (val == best_val && id < best_id)`).
// Block = 128 threads (4 rows per block). Grid = (ceil(N/4),).
// Writes 1 (best_val, best_id) per block into partial buffers.
template <Mode mode>
__global__ void lm_head_greedy_stage1(const uint32_t *codes, const Params *params,
                                      const uint32_t *a, const int32_t *sums, float sx, int n,
                                      int groups, float *block_vals, int32_t *block_ids) {
    unsigned lane = threadIdx.x % 32, slot = threadIdx.x / 32;
    int row = int(blockIdx.x) * 4 + int(slot);
    bool valid = row < n;

    __shared__ float lut[4][16];
    float total = 0.0f;
    for (int g = 0; g < groups; ++g) {
        size_t j = valid ? (size_t(row) * groups + g) : 0;
        float s = valid ? float(params[j].scale) : 0.0f;
        float o = valid ? float(params[j].offset) : 0.0f;
        uint32_t w = valid ? codes[j * 32 + lane] : 0u;
        unsigned base = unsigned(g) * 64 + lane * 2;
        if constexpr (mode == Grouped) {
            int dot = valid ? lane_dot(w, a[base], a[base + 1]) : 0;
            for (int d = 16; d; d /= 2)
                dot += __shfl_down(dot, d, 32);
            if (!lane && valid)
                total += (dot + sums[g] * o) * s;
        } else {
            if constexpr (mode == Lut) {
                if (lane < 16 && valid)
                    lut[slot][lane] = lm_round_bf16((lane + o) * s);
                __syncthreads();
            }
            float sum = 0.0f;
            if (valid) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    unsigned x = a[base + half];
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        int q = (w >> (b * 8 + half * 4)) & 15;
                        float wt = (mode == Lut) ? lut[slot][q] : lm_round_bf16((q + o) * s);
                        sum += wt * int8_t(x >> (8 * b));
                    }
                }
            }
            if constexpr (mode == Lut)
                __syncthreads();
            for (int d = 16; d; d /= 2)
                sum += __shfl_down(sum, d, 32);
            if (!lane && valid)
                total += sum;
        }
    }

    __shared__ float slot_vals[4];
    __shared__ int32_t slot_ids[4];
    if (lane == 0) {
        slot_vals[slot] = valid ? softcap_logit(total * sx) : -INFINITY;
        slot_ids[slot] = valid ? row : INT32_MAX;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float bv = slot_vals[0];
        int32_t bi = slot_ids[0];
        for (int k = 1; k < 4; ++k) {
            if (slot_vals[k] > bv || (slot_vals[k] == bv && slot_ids[k] < bi)) {
                bv = slot_vals[k];
                bi = slot_ids[k];
            }
        }
        block_vals[blockIdx.x] = bv;
        block_ids[blockIdx.x] = bi;
    }
}

// Tuned 8-lane/128-bit fused Grouped LM-head (M=1, K=6656, Groups=26) + softcap + local argmax.
// Grid = (ceil(N / 16),) = 12628 for N = 202048. Block = 128 threads (16 rows per block).
__global__ void tiled_lm_head_greedy_stage1(const uint32_t *codes, const Params *params,
                                            const uint32_t *a, const int32_t *sums, const float *sx,
                                            int n, float *block_vals, int32_t *block_ids) {
    constexpr unsigned kLanes = 8;
    constexpr unsigned kGroups = 26;
    constexpr unsigned kWidth = 32 / kLanes; // 4 words (128-bit load)
    unsigned lane = threadIdx.x % kLanes;
    unsigned row_in_block = threadIdx.x / kLanes; // 0..15
    int row = int(blockIdx.x) * 16 + int(row_in_block);
    bool valid = row < n;

    float total = 0.0f;
#pragma clang loop unroll(disable)
    for (unsigned g = 0; g < kGroups; ++g) {
        unsigned word = g * 32 + lane * kWidth;
        int32_t dot =
            valid ? packed_dot<kLanes>(codes + size_t(row) * kGroups * 32 + word, a + 2 * word)
                  : 0;
        for (unsigned d = kLanes / 2; d; d /= 2)
            dot += __shfl_down(dot, d, kLanes);
        if (!lane && valid) {
            Params p = params[size_t(row) * kGroups + g];
            total += (dot + sums[g] * float(p.offset)) * float(p.scale);
        }
    }

    __shared__ float sv[16];
    __shared__ int32_t si[16];
    if (lane == 0) {
        sv[row_in_block] = valid ? softcap_logit(total * (*sx)) : -INFINITY;
        si[row_in_block] = valid ? row : INT32_MAX;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float bv = sv[0];
        int32_t bi = si[0];
        for (int r = 1; r < 16; ++r) {
            if (sv[r] > bv || (sv[r] == bv && si[r] < bi)) {
                bv = sv[r];
                bi = si[r];
            }
        }
        block_vals[blockIdx.x] = bv;
        block_ids[blockIdx.x] = bi;
    }
}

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

} // namespace muse

#endif // __HIPCC__
