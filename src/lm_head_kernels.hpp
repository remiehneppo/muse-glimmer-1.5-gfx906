#pragma once
#include "bench_input.hpp"
#include "gemm.hpp"
#include "gemv_lanes.hpp"
#include "group_dot.hpp"
#include <cfloat>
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

// Fused Grouped LM-head (M=1, K=6656, N=202048) + softcap + block-local greedy argmax.
// Tie-breaking rule: smallest token ID wins (strictly `val > best_val || (val == best_val && id < best_id)`).
// Block = 128 threads (4 rows per block). Grid = (ceil(N/4),).
// Writes 1 (best_val, best_id) per block into partial buffers.
__global__ void lm_head_greedy_stage1(const uint32_t *codes, const Params *params,
                                      const uint32_t *a, const int32_t *sums, float sx, int n,
                                      int groups, float *block_vals, int32_t *block_ids) {
    unsigned lane = threadIdx.x % 32, slot = threadIdx.x / 32;
    int row = int(blockIdx.x) * 4 + int(slot);
    bool valid = row < n;

    float total = 0.0f;
    for (int g = 0; g < groups; ++g) {
        size_t j = valid ? (size_t(row) * groups + g) : 0;
        float s = valid ? float(params[j].scale) : 0.0f;
        float o = valid ? float(params[j].offset) : 0.0f;
        uint32_t w = valid ? codes[j * 32 + lane] : 0u;
        unsigned base = unsigned(g) * 64 + lane * 2;
        int dot = valid ? lane_dot(w, a[base], a[base + 1]) : 0;
        for (int d = 16; d; d /= 2)
            dot += __shfl_down(dot, d, 32);
        if (!lane && valid)
            total += (dot + sums[g] * o) * s;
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
// Benchmark paired group loads without changing the FP32 accumulation order.
#ifdef MUSE_BENCH_DECODE_PAIR
#pragma unroll 2
#else
#pragma clang loop unroll(disable)
#endif
    for (unsigned g = 0; g < kGroups; ++g) {
        unsigned i = weight_group<kProjectionRows>(row, kGroups, g);
        Params p = params[i];
        int32_t dot = packed_dot<kLanes>(codes + i * 32 + lane * kWidth,
                                         a + g * 64 + lane * 2 * kWidth);
        dot += __builtin_amdgcn_mov_dpp(dot, 0x104, 15, 15, 0);
        dot += __builtin_amdgcn_mov_dpp(dot, 0x102, 15, 15, 0);
        dot += __builtin_amdgcn_mov_dpp(dot, 0x101, 15, 15, 0);
        total += (dot + sums[g] * float(p.offset)) * float(p.scale);
    }

    // Only multiples of 8 hold complete dots. Merge adjacent ranges
    // in increasing row order so equality always keeps the lower ID.
    float best = valid ? softcap_logit(total * (*sx)) : -INFINITY;
    int id = valid ? row : INT32_MAX;
#pragma unroll
    for (int delta = 8; delta <= 32; delta *= 2) {
        float other = __shfl_down(best, delta, 64);
        int other_id = __shfl_down(id, delta, 64);
        if (other > best) {
            best = other;
            id = other_id;
        }
    }
    __shared__ float upper_val;
    __shared__ int upper_id;
    if (threadIdx.x == 64) {
        upper_val = best;
        upper_id = id;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        bool upper = upper_val > best;
        block_vals[blockIdx.x] = upper ? upper_val : best;
        block_ids[blockIdx.x] = upper ? upper_id : id;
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

// Fused verify-block LM-head epilogue: applies exact softcap_logit and reduces TileN columns
// per token inside w_lds with smallest-ID tie-breaking (zero 12.9 MiB VRAM logits write).
struct VerifyArgmaxStore {
    float *block_vals;
    int32_t *block_ids;

    template <unsigned TileM, unsigned TileN, unsigned RegM, unsigned RegN>
    __device__ __forceinline__ void operator()(uint32_t *scratch_lds,
                                               const float (&acc)[RegM][RegN], const float *sx,
                                               unsigned m, unsigned n, unsigned n_base,
                                               unsigned tm, unsigned tn, unsigned wtid,
                                               unsigned, float *) const {
        float *s_v = reinterpret_cast<float *>(scratch_lds);
        int32_t *s_i = reinterpret_cast<int32_t *>(s_v + TileM * TileN);
#pragma unroll
        for (unsigned rm = 0; rm < RegM; ++rm) {
            unsigned gm = tm * RegM + rm;
            float scale_x = (gm < m) ? sx[gm] : 0.0f;
#pragma unroll
            for (unsigned rn = 0; rn < RegN; ++rn) {
                unsigned gn = tn * RegN + rn;
                int row = int(n_base + gn);
                bool ok = (gm < m) && (unsigned(row) < n);
                s_v[gm * TileN + gn] = ok ? softcap_logit(acc[rm][rn] * scale_x) : -FLT_MAX;
                s_i[gm * TileN + gn] = ok ? row : INT32_MAX;
            }
        }
        // Caller wave (sub_id == 0) is a single Wave64 in lockstep.
        if (wtid < m) {
            unsigned gm = wtid;
            float bv = s_v[gm * TileN];
            int32_t bi = s_i[gm * TileN];
            for (unsigned gn = 1; gn < TileN; ++gn) {
                float v = s_v[gm * TileN + gn];
                int32_t id = s_i[gm * TileN + gn];
                if (v > bv || (v == bv && id < bi)) {
                    bv = v;
                    bi = id;
                }
            }
            size_t o = size_t(gm) * gridDim.x + blockIdx.x;
            block_vals[o] = bv;
            block_ids[o] = bi;
        }
    }
};

constexpr unsigned kVerifyArgmaxTileN = 32u;

inline unsigned verify_argmax_blocks(unsigned n) {
    return (n + kVerifyArgmaxTileN - 1u) / kVerifyArgmaxTileN;
}

// Launch stage-1 fused LM-head + softcap + per-tile argmax for M in [1..16].
// Returns grid.x (number of partial blocks written per token row).
inline unsigned launch_lm_head_verify_argmax_stage1(
    hipStream_t stream, const uint32_t *codes, const Params *params, const uint32_t *a,
    unsigned stride_a_words, const int32_t *sums, unsigned stride_sums, const float *sx,
    unsigned m, unsigned n, unsigned groups, float *block_vals, int32_t *block_ids) {
    unsigned nblocks = verify_argmax_blocks(n);
    VerifyArgmaxStore store{block_vals, block_ids};
    if (m <= 8u) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(gemm_splitg_smallm<8, 32, 1, 4, 4, 2, 4, false, VerifyArgmaxStore>),
            dim3(nblocks), dim3(256), 0, stream, codes, params, a, stride_a_words, sums,
            stride_sums, sx, m, n, groups, nullptr, 0u, store);
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(gemm_splitg_smallm<16, 32, 2, 4, 2, 3, 2, true, VerifyArgmaxStore>),
            dim3(nblocks), dim3(128), 0, stream, codes, params, a, stride_a_words, sums,
            stride_sums, sx, m, n, groups, nullptr, 0u, store);
    }
    return nblocks;
}

} // namespace muse

#endif // __HIPCC__
