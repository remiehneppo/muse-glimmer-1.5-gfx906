#pragma once
#include "a8.hpp"
#include "attention.hpp"
#include <cmath>
#include <cstdint>

namespace muse {

constexpr int kNumQHeads = 32;
constexpr int kNumKVHeads = 2;
constexpr int kHeadDim = 128;
constexpr int kQkvgCols = 8704; // Q(4096) + K(256) + V(256) + Gate(4096)
constexpr float kQScale = 3.87f;
constexpr float kRopeTheta = 500000.0f;
constexpr float kInvSqrtHeadDim = 0.08838834764831845f; // 1 / sqrt(128)

} // namespace muse

#ifdef __HIPCC__
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace muse {

// Precompute exact FP64 RoPE base frequencies on device (matches inline pow 0-ULP).
// Grid: (1,), Block: 64 threads.
__global__ void init_rope_freq(double *rope_freq) {
    int j = threadIdx.x;
    if (j < 64)
        rope_freq[j] = pow(double(kRopeTheta), -double(j) / 64.0);
}

// QK RMSNorm + half-split RoPE (local) / NoPE (global) + KV FP16 cache write.
// Input qkvg: [M, 8704] packed as [Q(4096), K(256), V(256), Gate(4096)].
// Outputs:
//   q_out: [M, 32, 128] FP32 (normalized, scaled by 3.87, RoPE if local)
//   k_cache, v_cache: [slots, 2, 128] FP16 written at slot = local ? (pos % slots) : pos
// Grid: (34 + 2, M) -> blockIdx.x in [0..31]: Q head, [32..33]: K head, [34..35]: V head.
// Block: 64 threads (1 Wave64; each thread owns pair (j, j+64) for half-split RoPE!).
template <bool HasFreqTable = true>
__device__ __forceinline__ void qkv_norm_rope_kv_write_impl(
    const float *qkvg, float *q_out, __half *k_cache, __half *v_cache, int pos, int tok,
    int slots, bool local, const double *rope_freq) {
    int bid = blockIdx.x;
    int j = threadIdx.x; // 0..63
    int slot = local ? (pos % slots) : pos;
    const float *row = qkvg + size_t(tok) * kQkvgCols;

    if (bid >= 34) {
        // V head (bid 34 -> kv_h 0, bid 35 -> kv_h 1): copy directly to FP16 cache (never RoPE).
        int kv_h = bid - 34;
        const float *v_in = row + 4096 + 256 + kv_h * kHeadDim;
        __half *v_dst = v_cache + (size_t(slot) * kNumKVHeads + kv_h) * kHeadDim;
        v_dst[j] = __float2half(v_in[j]);
        v_dst[j + 64] = __float2half(v_in[j + 64]);
        return;
    }

    bool is_q = (bid < 32);
    int head = is_q ? bid : (bid - 32);
    const float *in_ptr = is_q ? (row + head * kHeadDim) : (row + 4096 + head * kHeadDim);

    float a = in_ptr[j];
    float b = in_ptr[j + 64];
    float sq = a * a + b * b;
    for (int d = 32; d; d /= 2)
        sq += __shfl_down(sq, d, 64);
    float inv_rms = rsqrtf(__shfl(sq, 0, 64) / float(kHeadDim) + 1e-5f);
    if (is_q)
        inv_rms *= kQScale;

    a *= inv_rms;
    b *= inv_rms;

    if (local) {
        double freq;
        if constexpr (HasFreqTable) {
            freq = rope_freq[j];
        } else {
            freq = rope_freq ? rope_freq[j] : pow(double(kRopeTheta), -double(j) / 64.0);
        }
        double angle = double(pos) * freq;
        double sd, cd;
        sincos(angle, &sd, &cd);
        float s = float(sd), c = float(cd);
        float ra = a * c - b * s;
        float rb = b * c + a * s;
        a = ra;
        b = rb;
    }

    if (is_q) {
        float *dst = q_out + (size_t(tok) * kNumQHeads + head) * kHeadDim;
        dst[j] = a;
        dst[j + 64] = b;
    } else {
        __half *k_dst = k_cache + (size_t(slot) * kNumKVHeads + head) * kHeadDim;
        k_dst[j] = __float2half(a);
        k_dst[j + 64] = __float2half(b);
    }
}

__global__ void qkv_norm_rope_kv_write(const float *qkvg, float *q_out, __half *k_cache,
                                       __half *v_cache, int pos_base, int m, int slots,
                                       bool local, const double *rope_freq) {
    int tok = blockIdx.y;
    if (tok >= m || threadIdx.x >= 64)
        return;
    qkv_norm_rope_kv_write_impl<true>(qkvg, q_out, k_cache, v_cache, pos_base + tok, tok, slots,
                                      local, rope_freq);
}

// Device-position decode/verify variant for HIP Graph capture across steps.
__global__ void qkv_norm_rope_kv_write_devpos(const float *qkvg, float *q_out, __half *k_cache,
                                              __half *v_cache, const int32_t *d_pos,
                                              const double *rope_freq, int slots, bool local) {
    if (threadIdx.x >= 64)
        return;
    qkv_norm_rope_kv_write_impl<true>(qkvg, q_out, k_cache, v_cache, *d_pos + int(blockIdx.y), int(blockIdx.y), slots, local,
                                      rope_freq);
}

// Single-pass or split-K GQA attention for SWA ring (local) or global FP16 KV cache.
// Supports shared-KV GQA: `HeadsPerBlock` Q heads (1, 2, 4, or 8) share the same KV head
// within one workgroup, loading each K/V vector from HBM once per workgroup!
//
// Each Q head is handled by 1 Wave64 (64 threads, 2 dims per thread: j and j+64).
// BlockDim = HeadsPerBlock * 64 threads.
// Grid = (32 / HeadsPerBlock, M, splits).
//
// When splits == 1: writes gated output directly into `out[tok, head, 128]` (applying sigmoid(gate)
// if gate != nullptr).
// When splits > 1: writes partial (max, sum_exp, acc[128]) per (tok, head, split) into scratch,
// to be combined by `attention_splitk_reduce`.
template <int HeadsPerBlock>
__device__ __forceinline__ void attention_fp16_impl(
    const float *q, const __half *k_cache, const __half *v_cache, const float *qkvg_for_gate,
    float *out, float *partial_m, float *partial_l, float *partial_o, int pos, int tok, int slots,
    bool local, int splits) {
    static_assert(HeadsPerBlock == 1 || HeadsPerBlock == 2 || HeadsPerBlock == 4 ||
                  HeadsPerBlock == 8);
    int wave = threadIdx.x / 64;
    int j = threadIdx.x % 64;
    int head = blockIdx.x * HeadsPerBlock + wave;
    int seg = blockIdx.z;
    if (head >= kNumQHeads)
        return;

    int kv_h = head / (kNumQHeads / kNumKVHeads); // 16 Q heads per KV head
    KeyRanges ranges = key_ranges(pos, slots, local, seg, splits);

    const float *q_ptr = q + (size_t(tok) * kNumQHeads + head) * kHeadDim;
    float q0 = q_ptr[j] * kInvSqrtHeadDim;
    float q1 = q_ptr[j + 64] * kInvSqrtHeadDim;

    // Shared memory buffer for a tile of K and V (one KV vector at a time, or tile of 16).
    constexpr int kTileKV = 16;
    __shared__ float k_lds[kTileKV][kHeadDim];
    __shared__ float v_lds[kTileKV][kHeadDim];

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    auto process_span = [&](KeySpan span) {
        for (int off = 0; off < span.length; off += kTileKV) {
            int count = span.length - off;
            if (count > kTileKV)
                count = kTileKV;

            // Cooperatively load `count` K and V vectors into LDS once for all HeadsPerBlock!
            int total_pairs = count * 64;
            for (int idx = threadIdx.x; idx < total_pairs; idx += HeadsPerBlock * 64) {
                int t = idx / 64;
                int d = idx % 64;
                int slot = span.first + off + t;
                const __half *kp = k_cache + (size_t(slot) * kNumKVHeads + kv_h) * kHeadDim;
                const __half *vp = v_cache + (size_t(slot) * kNumKVHeads + kv_h) * kHeadDim;
                k_lds[t][d] = __half2float(kp[d]);
                k_lds[t][d + 64] = __half2float(kp[d + 64]);
                v_lds[t][d] = __half2float(vp[d]);
                v_lds[t][d + 64] = __half2float(vp[d + 64]);
            }
            __syncthreads();

            for (int t = 0; t < count; ++t) {
                float dot = q0 * k_lds[t][j] + q1 * k_lds[t][j + 64];
                for (int d = 32; d; d /= 2)
                    dot += __shfl_down(dot, d, 64);
                float score = __shfl(dot, 0, 64);

                float new_max = fmaxf(m_max, score);
                float scale_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_max);
                float p = expf(score - new_max);
                l_sum = l_sum * scale_old + p;
                acc0 = acc0 * scale_old + p * v_lds[t][j];
                acc1 = acc1 * scale_old + p * v_lds[t][j + 64];
                m_max = new_max;
            }
            __syncthreads();
        }
    };

    if (ranges.first.length > 0)
        process_span(ranges.first);
    if (ranges.second.length > 0)
        process_span(ranges.second);

    if (splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        float o0 = acc0 * inv_l;
        float o1 = acc1 * inv_l;
        if (qkvg_for_gate) {
            const float *gate = qkvg_for_gate + size_t(tok) * kQkvgCols + 4096 + 512 + head * kHeadDim;
            float g0 = 1.0f / (1.0f + expf(-gate[j]));
            float g1 = 1.0f / (1.0f + expf(-gate[j + 64]));
            o0 *= g0;
            o1 *= g1;
        }
        float *dst = out + (size_t(tok) * kNumQHeads + head) * kHeadDim;
        dst[j] = o0;
        dst[j + 64] = o1;
    } else {
        size_t idx = (size_t(tok) * kNumQHeads + head) * splits + seg;
        if (j == 0) {
            partial_m[idx] = m_max;
            partial_l[idx] = l_sum;
        }
        float *po = partial_o + idx * kHeadDim;
        po[j] = acc0;
        po[j + 64] = acc1;
    }
}

template <int HeadsPerBlock>
__global__ void attention_fp16(const float *q, const __half *k_cache, const __half *v_cache,
                               const float *qkvg_for_gate, float *out, float *partial_m,
                               float *partial_l, float *partial_o, int pos_base, int m, int slots,
                               bool local, int splits) {
    int tok = blockIdx.y;
    if (tok >= m)
        return;
    attention_fp16_impl<HeadsPerBlock>(q, k_cache, v_cache, qkvg_for_gate, out, partial_m,
                                       partial_l, partial_o, pos_base + tok, tok, slots, local,
                                       splits);
}

// Combine split-K partial softmax states (m, l, o) across `splits` segments and apply sigmoid(gate).
// Grid: (32, M), Block: one lane per output component.
// Each wave computes the same maximum and denominator independently.
// Keep long decode separate: a shared runtime branch penalizes SWA, and
// a shared templated body regressed long reductions on gfx906.
// The caller guarantees a whole number of Wave64 tiles.
__global__ __launch_bounds__(kHeadDim, 1) void attention_splitk_reduce_long(const float *partial_m,
                                                                       const float *partial_l,
                                                                       const float *partial_o,
                                                                       const float *qkvg_for_gate,
                                                                       float *out, int m, int splits) {
    int head = blockIdx.x;
    int tok = blockIdx.y;
    int j = threadIdx.x;
    if (tok >= m || head >= kNumQHeads || j >= kHeadDim)
        return;

    size_t base = (size_t(tok) * kNumQHeads + head) * splits;
    // Empty partitions store (-inf, 0, 0). Every query sees at least
    // its own key, so the block maximum is finite and their weight is zero.
    // Avoid a branch per partition so the compiler can overlap loads.
    float global_m = -INFINITY;
    for (int s = j % 64; s < splits; s += 64)
        global_m = fmaxf(global_m, partial_m[base + s]);
#pragma unroll
    for (int d = 32; d; d >>= 1)
        global_m = fmaxf(global_m, __shfl_xor(global_m, d, 64));

    float total_l = 0.0f;
    float acc = 0.0f;
    // A full wave computes 64 softmax factors once. Broadcast each pair
    // in partition order to preserve the serial FP32 sums for every column.
    for (int first = 0; first < splits; first += 64) {
        const size_t idx = base + first + j % 64;
        float weight = expf(partial_m[idx] - global_m);
        float norm = partial_l[idx] * weight;
#pragma clang loop unroll_count(8)
        for (int lane = 0; lane < 64; ++lane) {
            float w = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(weight), lane));
            total_l += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(norm), lane));
            acc += partial_o[(base + first + lane) * kHeadDim + j] * w;
        }
    }

    float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
    float value = acc * inv_l;
    if (qkvg_for_gate) {
        const float *gate = qkvg_for_gate + size_t(tok) * kQkvgCols + 4096 + 512 + head * kHeadDim;
        value *= 1.0f / (1.0f + expf(-gate[j]));
    }
    float *dst = out + (size_t(tok) * kNumQHeads + head) * kHeadDim;
    dst[j] = value;
}

__global__ __launch_bounds__(kHeadDim, 1) void attention_splitk_reduce(const float *partial_m,
                                                                       const float *partial_l,
                                                                       const float *partial_o,
                                                                       const float *qkvg_for_gate,
                                                                       float *out, int m, int splits) {
    int head = blockIdx.x;
    int tok = blockIdx.y;
    int j = threadIdx.x;
    if (tok >= m || head >= kNumQHeads || j >= kHeadDim)
        return;

    size_t base = (size_t(tok) * kNumQHeads + head) * splits;
    // Empty partitions store (-inf, 0, 0). Every query sees at least
    // its own key, so the block maximum is finite and their weight is zero.
    // Avoid a branch per partition so the compiler can overlap loads.
    float global_m = -INFINITY;
    for (int s = j % 64; s < splits; s += 64)
        global_m = fmaxf(global_m, partial_m[base + s]);
#pragma unroll
    for (int d = 32; d; d >>= 1)
        global_m = fmaxf(global_m, __shfl_xor(global_m, d, 64));

    float total_l = 0.0f;
    float acc = 0.0f;
#pragma clang loop unroll_count(16)
    for (int s = 0; s < splits; ++s) {
        float w = expf(partial_m[base + s] - global_m);
        total_l += partial_l[base + s] * w;
        const float *po = partial_o + (base + s) * kHeadDim;
        acc += po[j] * w;
    }

    float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
    float value = acc * inv_l;
    if (qkvg_for_gate) {
        const float *gate = qkvg_for_gate + size_t(tok) * kQkvgCols + 4096 + 512 + head * kHeadDim;
        value *= 1.0f / (1.0f + expf(-gate[j]));
    }
    float *dst = out + (size_t(tok) * kNumQHeads + head) * kHeadDim;
    dst[j] = value;
}

inline void launch_attention_reduce(hipStream_t stream, AttentionReducerKind kind, const float *pm,
                                    const float *pl, const float *po, const float *qkvg, float *out,
                                    int m, int splits) {
    if (kind == AttentionReducerKind::Long) {
        hipLaunchKernelGGL(attention_splitk_reduce_long, dim3(kNumQHeads, m), kHeadDim, 0, stream,
                           pm, pl, po, qkvg, out, m, splits);
    } else if (kind == AttentionReducerKind::Short) {
        hipLaunchKernelGGL(attention_splitk_reduce, dim3(kNumQHeads, m), kHeadDim, 0, stream, pm,
                           pl, po, qkvg, out, m, splits);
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

} // namespace muse

#endif // __HIPCC__
