#pragma once
#include "w4a16_kernels.hpp"
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <vector>

namespace muse {

// Deterministic tie-breaking comparator for DFlash-2 candidate selection:
// higher logit wins; exact ties prefer lower token ID.
inline bool dflash_cand_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

// Compute DFlash SWA ring slot for an absolute token position `pos` given `window` (power of 2).
inline int dflash_ring_slot(int pos, int window) {
    return pos & (window - 1);
}

// Only full chunks that will be overwritten before the next snapshot or draft can be
// elided. Keep the original batch boundaries for W4A16 projections.
constexpr int dflash_expired_prefix(int suffix, int chunk, int window, bool allow_skip,
                                     int pos = 0, int interval = 0, bool tail_checkpoint = false) {
    // Chunks begin at the reused prefix, which need not be chunk-aligned.
    // The extra snapshot observes the ring before the last (possibly short) chunk.
    if (tail_checkpoint && suffix > chunk)
        suffix = ((suffix - 1) / chunk) * chunk;
    if (interval > 0) {
        // The server saves after the chunk crossing an absolute interval.
        const int distance = interval - pos % interval;
        const int64_t boundary = int64_t((distance - 1) / chunk + 1) * chunk;
        if (boundary < suffix)
            suffix = int(boundary);
    }
    return !allow_skip || suffix <= window ? 0 : (suffix - window) / chunk * chunk;
}

// Select GQA-4 split-K partition count for assistant bidirectional-in-block attention.
inline int dflash_attn_splits(int total_keys) {
    return (total_keys <= 128) ? 1 : (total_keys <= 1024) ? 8 : 16;
}

// EMA adaptive draft block policy: switches between {16, 8, 4} and bypasses the drafter
// for kBypassSteps standalone 1-token steps when acceptance stays below 0.18 at block=4.
struct AdaptiveDraftPolicy {
    static constexpr int kBypassSteps = 8;

    float alpha = 0.35f;
    float ema = 0.45f;
    int block_size = 16;
    int bypass_remaining = 0;
    int cycles_at_block = 0;
    int transitions = 0;
    int bypass_bursts = 0;

    explicit AdaptiveDraftPolicy(int initial_block = 16)
        : block_size((initial_block == 4 || initial_block == 8 || initial_block == 16)
                         ? initial_block
                         : 16) {}

    bool in_bypass() const { return bypass_remaining > 0; }
    int current_block() const { return block_size; }

    void consume_bypass_step() {
        if (bypass_remaining <= 0)
            return;
        --bypass_remaining;
        if (bypass_remaining == 0) {
            block_size = 4;
            ema = 0.25f;
            cycles_at_block = 0;
            ++transitions;
        }
    }

    void observe(int accepted_drafts) {
        if (block_size <= 1)
            return;
        float denom = float(block_size - 1);
        float rate = float(accepted_drafts) / denom;
        if (rate < 0.0f)
            rate = 0.0f;
        if (rate > 1.0f)
            rate = 1.0f;
        ema = alpha * rate + (1.0f - alpha) * ema;
        ++cycles_at_block;
        if (cycles_at_block < 2)
            return;

        auto transition_to = [&](int next_block) {
            float scaled = ema * float(block_size - 1) / float(next_block - 1);
            ema = (scaled < 1.0f) ? scaled : 1.0f;
            block_size = next_block;
            cycles_at_block = 0;
            ++transitions;
        };

        if (block_size == 16) {
            if (ema < 0.20f)
                transition_to(8);
        } else if (block_size == 8) {
            if (ema < 0.24f)
                transition_to(4);
            else if (ema >= 0.52f)
                transition_to(16);
        } else if (block_size == 4) {
            if (ema < 0.18f) {
                bypass_remaining = kBypassSteps;
                cycles_at_block = 0;
                ++bypass_bursts;
                ++transitions;
            } else if (ema >= 0.55f) {
                transition_to(8);
            }
        }
    }
};

#ifdef __HIPCC__

// Prepare draft input IDs [anchor, mask, mask, ...] on device for HIP Graph replay.
// Grid: (1), Block: 64.
__launch_bounds__(64)
__global__ void dflash_prepare_draft_ids_kernel(const int32_t *d_anchor, int32_t mask_token,
                                                int block_size, int32_t *d_ids) {
    int i = int(threadIdx.x);
    if (i < block_size)
        d_ids[i] = (i == 0) ? d_anchor[0] : mask_token;
}

// Pack [anchor, d_draft_out[0..block_size-2]] directly into target verify off_ids on device.
// Grid: (1), Block: 64.
__launch_bounds__(64)
__global__ void dflash_pack_verify_ids_kernel(int32_t anchor, const int32_t *d_draft_out,
                                              int block_size, int32_t *d_verify_ids) {
    int i = int(threadIdx.x);
    if (i < block_size)
        d_verify_ids[i] = (i == 0) ? anchor : d_draft_out[i - 1];
}

__device__ __forceinline__ bool dflash_cand_better_dev(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

// Raw W4A16 BF16 embedding lookup (`no embed_norm`), preserving exact Meta `bf16((q + o) * s)`.
// Grid: (groups = hidden / 256, m), Block: 256.
__launch_bounds__(256)
__global__ void dflash_embed_bf16_kernel(const uint32_t *embed_codes, const Params *embed_meta,
                                         const int32_t *token_ids, unsigned hidden,
                                         uint16_t *out_bf16) {
    unsigned g = blockIdx.x;
    unsigned tok = blockIdx.y;
    unsigned groups = hidden >> 8;
    unsigned col_g = threadIdx.x;
    int32_t id = token_ids[tok];
    size_t j = size_t(id) * groups + g;
    Params p = embed_meta[j];
    unsigned lane = col_g >> 3;
    unsigned half = (col_g >> 2) & 1u;
    unsigned b = col_g & 3u;
    unsigned shift = b * 8u + half * 4u;
    uint32_t w = embed_codes[j * 32 + lane];
    int q = int((w >> shift) & 15u);
    float wt = round_bf16_dev((float(q) + float(p.offset)) * float(p.scale));
    out_bf16[size_t(tok) * hidden + size_t(g) * 256u + col_g] = f32_to_bf16_rtne(wt);
}

// Uncentered RMSNorm on BF16 tensor [m, dim] -> BF16 [m, dim]. Grid: (m), Block: 256.
__launch_bounds__(256)
__global__ void dflash_rmsnorm_bf16_kernel(const uint16_t *x_bf16, const uint16_t *weight_bf16,
                                           unsigned dim, float eps, uint16_t *out_bf16) {
    unsigned tok = blockIdx.x;
    unsigned tid = threadIdx.x;
    const uint16_t *x = x_bf16 + size_t(tok) * dim;
    uint16_t *y = out_bf16 + size_t(tok) * dim;

    float sq = 0.0f;
    for (unsigned c = tid; c < dim; c += 256u) {
        float v = bf16_to_f32_dev(x[c]);
        sq = fmaf(v, v, sq);
    }
    for (int d = 32; d; d >>= 1)
        sq += __shfl_down(sq, d, 64);

    __shared__ float wave_sq[4];
    int wave = int(tid >> 6);
    int lane = int(tid & 63);
    if (lane == 0)
        wave_sq[wave] = sq;
    __syncthreads();

    float total_sq = 0.0f;
    if (tid < 4)
        total_sq = wave_sq[tid];
    if (wave == 0) {
        total_sq += __shfl_down(total_sq, 2, 64);
        total_sq += __shfl_down(total_sq, 1, 64);
        if (tid == 0)
            wave_sq[0] = rsqrtf(total_sq / float(dim) + eps);
    }
    __syncthreads();
    float inv_rms = wave_sq[0];

    for (unsigned c = tid; c < dim; c += 256u) {
        float v = bf16_to_f32_dev(x[c]);
        float w = bf16_to_f32_dev(weight_bf16[c]);
        y[c] = f32_to_bf16_rtne(v * inv_rms * w);
    }
}

// Per-head uncentered RMSNorm (`head_dim = 128`) + half-split RoPE (`theta = 500000.0`).
// If `write_ring` is true, writes `[pos_ring, head, 128]` into `out_bf16` with stride `num_heads * 128`,
// otherwise writes `[tok, head, 128]`. Grid: (num_heads, m), Block: 64.
template <bool WriteRing>
__launch_bounds__(64)
__global__ void dflash_head_norm_rope_bf16_kernel(const uint16_t *src_bf16,
                                                  const uint16_t *weight_bf16, unsigned num_heads,
                                                  int pos_base, int window, float eps, double theta,
                                                  uint16_t *out_bf16, unsigned src_stride = 0,
                                                  const int32_t *d_pos_base = nullptr) {
    unsigned head = blockIdx.x;
    unsigned tok = blockIdx.y;
    unsigned lane = threadIdx.x;  // 0..63 -> pairs (lane, lane + 64) for head_dim = 128
    unsigned s_row = src_stride ? src_stride : (num_heads * 128u);
    size_t row_off = size_t(tok) * s_row + size_t(head) * 128u;
    float x0 = bf16_to_f32_dev(src_bf16[row_off + lane]);
    float x1 = bf16_to_f32_dev(src_bf16[row_off + lane + 64u]);

    float sq = fmaf(x0, x0, x1 * x1);
    for (int d = 32; d; d >>= 1)
        sq += __shfl_down(sq, d, 64);
    sq = __shfl(sq, 0, 64);
    float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    float w0 = bf16_to_f32_dev(weight_bf16[lane]);
    float w1 = bf16_to_f32_dev(weight_bf16[lane + 64u]);
    float n0 = round_bf16_dev(x0 * inv_rms * w0);
    float n1 = round_bf16_dev(x1 * inv_rms * w1);

    int base_p = d_pos_base ? d_pos_base[0] : pos_base;
    int abs_pos = base_p + int(tok);
    double inv_freq = 1.0 / pow(theta, double(lane * 2u) / 128.0);
    double ang = double(abs_pos) * inv_freq;
    float c = round_bf16_dev(float(cos(ang)));
    float s = round_bf16_dev(float(sin(ang)));

    float r0 = n0 * c - n1 * s;
    float r1 = n1 * c + n0 * s;

    unsigned dst_tok = WriteRing ? unsigned(abs_pos & (window - 1)) : tok;
    size_t dst_off = (size_t(dst_tok) * num_heads + head) * 128u;
    out_bf16[dst_off + lane] = f32_to_bf16_rtne(r0);
    out_bf16[dst_off + lane + 64u] = f32_to_bf16_rtne(r1);
}

// Copy V `[m, kv_heads, 128]` into ring `[abs_pos & (window - 1), kv_heads, 128]`.
// Grid: (kv_heads, m), Block: 64.
__launch_bounds__(64)
__global__ void dflash_commit_v_ring_bf16_kernel(const uint16_t *v_bf16, unsigned kv_heads,
                                                 int pos_base, int window, uint16_t *v_ring_bf16,
                                                 unsigned src_stride = 0) {
    unsigned head = blockIdx.x;
    unsigned tok = blockIdx.y;
    unsigned lane = threadIdx.x;
    unsigned s_row = src_stride ? src_stride : (kv_heads * 128u);
    size_t src_off = size_t(tok) * s_row + size_t(head) * 128u;
    unsigned dst_tok = unsigned((pos_base + int(tok)) & (window - 1));
    size_t dst_off = (size_t(dst_tok) * kv_heads + head) * 128u;
    v_ring_bf16[dst_off + lane] = v_bf16[src_off + lane];
    v_ring_bf16[dst_off + lane + 64u] = v_bf16[src_off + lane + 64u];
}

// Two-tap grouped dynamic convolution (`group_size = 16`, `num_groups = 416`, clamped at tok == 0).
// Grid: (hidden / 256, m), Block: 256.
__launch_bounds__(256)
__global__ void dflash_conv2_bf16_kernel(const uint16_t *x_bf16, const uint16_t *base_kernel,
                                         const uint16_t *k_proj_bf16, unsigned hidden,
                                         unsigned side, uint16_t *out_bf16) {
    unsigned ch = blockIdx.x * 256u + threadIdx.x;
    unsigned tok = blockIdx.y;
    if (ch >= hidden)
        return;
    unsigned num_groups = hidden >> 4;
    unsigned grp = ch >> 4;

    float x_cur = bf16_to_f32_dev(x_bf16[size_t(tok) * hidden + ch]);
    float x_prev = (tok > 0u) ? bf16_to_f32_dev(x_bf16[size_t(tok - 1u) * hidden + ch]) : 0.0f;

    const uint16_t *bk0 = base_kernel + size_t(side * 2u + 0u) * hidden;
    const uint16_t *bk1 = base_kernel + size_t(side * 2u + 1u) * hidden;
    size_t kp_base = (size_t(tok) * 4u + size_t(side * 2u)) * num_groups + grp;
    float k0 = round_bf16_dev(bf16_to_f32_dev(bk0[ch]) + bf16_to_f32_dev(k_proj_bf16[kp_base]));
    float k1 = round_bf16_dev(bf16_to_f32_dev(bk1[ch]) +
                              bf16_to_f32_dev(k_proj_bf16[kp_base + num_groups]));
    out_bf16[size_t(tok) * hidden + ch] = f32_to_bf16_rtne(fmaf(x_prev, k1, x_cur * k0));
}

// Bidirectional-in-block GQA attention (32 Q / 8 KV, head_dim = 128) with SWA-2048 ring context KV.
// Grid: (num_q_heads, block_size), Block: 64.
__launch_bounds__(64)
__global__ void dflash_attn_bf16_kernel(const uint16_t *q_bf16, const uint16_t *k_ring_bf16,
                                        const uint16_t *v_ring_bf16, const uint16_t *k_draft_bf16,
                                        const uint16_t *v_draft_bf16, int ctx_len, int block_size,
                                        int window, unsigned num_q_heads, unsigned num_kv_heads,
                                        float scale, uint16_t *out_bf16) {
    unsigned hq = blockIdx.x;
    unsigned tok = blockIdx.y;
    unsigned lane = threadIdx.x;
    unsigned hkv = hq / (num_q_heads / num_kv_heads);

    size_t q_off = (size_t(tok) * num_q_heads + hq) * 128u;
    float q0 = bf16_to_f32_dev(q_bf16[q_off + lane]);
    float q1 = bf16_to_f32_dev(q_bf16[q_off + lane + 64u]);

    int ctx_count = (ctx_len < window) ? ctx_len : window;
    int ctx_start = ctx_len - ctx_count;
    int total_keys = ctx_count + block_size;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int t = 0; t < total_keys; ++t) {
        size_t kv_off;
        const uint16_t *kp;
        const uint16_t *vp;
        if (t < ctx_count) {
            int abs_p = ctx_start + t;
            unsigned slot = unsigned(abs_p & (window - 1));
            kv_off = (size_t(slot) * num_kv_heads + hkv) * 128u;
            kp = k_ring_bf16 + kv_off;
            vp = v_ring_bf16 + kv_off;
        } else {
            int dt = t - ctx_count;
            kv_off = (size_t(dt) * num_kv_heads + hkv) * 128u;
            kp = k_draft_bf16 + kv_off;
            vp = v_draft_bf16 + kv_off;
        }
        float k0 = bf16_to_f32_dev(kp[lane]);
        float k1 = bf16_to_f32_dev(kp[lane + 64u]);
        float dot = fmaf(q0, k0, q1 * k1);
        for (int d = 32; d; d >>= 1)
            dot += __shfl_down(dot, d, 64);
        float score = __shfl(dot, 0, 64) * scale;

        float v0 = bf16_to_f32_dev(vp[lane]);
        float v1 = bf16_to_f32_dev(vp[lane + 64u]);

        float m_new = fmaxf(m_max, score);
        float alpha = (t == 0) ? 0.0f : expf(m_max - m_new);
        float w = expf(score - m_new);
        l_sum = fmaf(l_sum, alpha, w);
        acc0 = fmaf(acc0, alpha, w * v0);
        acc1 = fmaf(acc1, alpha, w * v1);
        m_max = m_new;
    }

    float inv_l = 1.0f / l_sum;
    size_t out_off = (size_t(tok) * num_q_heads + hq) * 128u;
    out_bf16[out_off + lane] = f32_to_bf16_rtne(acc0 * inv_l);
    out_bf16[out_off + lane + 64u] = f32_to_bf16_rtne(acc1 * inv_l);
}

__device__ __forceinline__ float dflash_dpp_sum64(float x) {
    // XOR 8 (half-row rot), XOR 4 (ds_swizzle), XOR 2 (0x4e), XOR 1 (0xb1), then shfl 16 & 32.
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x128, 15, 15, 0));
    x += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 31 | (4 << 10)));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x4e, 15, 15, 0));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0xb1, 15, 15, 0));
    x += __shfl_xor(x, 16, 64);
    x += __shfl_xor(x, 32, 64);
    return x;
}

// GQA-4 Split-K fdot2 bidirectional-in-block attention (4 waves share K/V in LDS per KV head).
// Grid: (num_kv_heads, block_size, Splits), Block: 256.
template <int Splits>
__global__ __launch_bounds__(256, 2)
void dflash_attn_gqa4_fdot2_kernel(const uint16_t *__restrict__ q_bf16,
                                   const uint16_t *__restrict__ k_ring,
                                   const uint16_t *__restrict__ v_ring,
                                   const uint16_t *__restrict__ k_draft,
                                   const uint16_t *__restrict__ v_draft,
                                   int ctx_len, int block_size, int window,
                                   unsigned num_q_heads, unsigned num_kv_heads,
                                   unsigned v_draft_stride, float scale,
                                   float *__restrict__ pm, float *__restrict__ pl,
                                   float *__restrict__ po, uint16_t *__restrict__ out_bf16,
                                   const int32_t *__restrict__ d_ctx_len = nullptr) {
    unsigned hkv = blockIdx.x, tok = blockIdx.y, seg = blockIdx.z;
    unsigned wave = threadIdx.x >> 6, lane = threadIdx.x & 63u;
    unsigned hq = hkv * 4u + wave;

    constexpr float log2e = 1.44269504089f;
    size_t q_off = (size_t(tok) * num_q_heads + hq) * 128u + lane * 2u;
    uint32_t q_raw = *reinterpret_cast<const uint32_t *>(q_bf16 + q_off);
    F16x2 q_h = cvt_pk_f16(__uint_as_float(q_raw << 16) * (scale * log2e),
                           __uint_as_float(q_raw & 0xffff0000u) * (scale * log2e));

    int cur_ctx = d_ctx_len ? d_ctx_len[0] : ctx_len;
    int ctx_count = (cur_ctx < window) ? cur_ctx : window;
    int ctx_start = cur_ctx - ctx_count;
    int total_keys = ctx_count + block_size;
    int k_beg = (total_keys * int(seg)) / Splits;
    int k_end = (total_keys * int(seg + 1u)) / Splits;
    unsigned vd_s64 = (v_draft_stride ? v_draft_stride : (num_kv_heads * 128u)) >> 1;

    constexpr int kTile = 16;
    __shared__ __align__(16) F16x2 k_lds[kTile][64];
    __shared__ __align__(16) F16x2 v_lds[kTile][64];

    float m_max = -INFINITY, l_sum = 0.0f, a0 = 0.0f, a1 = 0.0f;
    for (int base = k_beg; base < k_end; base += kTile) {
        int cnt = min(kTile, k_end - base);
        for (int idx = int(threadIdx.x); idx < cnt * 64; idx += 256) {
            int kt = idx >> 6, d2 = idx & 63, t = base + kt;
            const uint32_t *kp, *vp;
            if (t < ctx_count) {
                unsigned slot = unsigned((ctx_start + t) & (window - 1));
                size_t off = (size_t(slot) * num_kv_heads + hkv) * 64u + d2;
                kp = reinterpret_cast<const uint32_t *>(k_ring) + off;
                vp = reinterpret_cast<const uint32_t *>(v_ring) + off;
            } else {
                int dt = t - ctx_count;
                kp = reinterpret_cast<const uint32_t *>(k_draft) +
                     (size_t(dt) * num_kv_heads + hkv) * 64u + d2;
                vp = reinterpret_cast<const uint32_t *>(v_draft) +
                     size_t(dt) * vd_s64 + size_t(hkv) * 64u + d2;
            }
            k_lds[kt][d2] = pk_bf16_to_f16x2(*kp);
            v_lds[kt][d2] = pk_bf16_to_f16x2(*vp);
        }
        __syncthreads();
        for (int kt = 0; kt < cnt; ++kt) {
            float score = dflash_dpp_sum64(__builtin_amdgcn_fdot2(q_h, k_lds[kt][lane], 0.0f, false));
            float m_new = fmaxf(m_max, score);
            float alpha = (m_max == -INFINITY) ? 0.0f : exp2f(m_max - m_new);
            float w = exp2f(score - m_new);
            l_sum = fmaf(l_sum, alpha, w);
            F16x2 vh = v_lds[kt][lane];
            a0 = fmaf(a0, alpha, w * float(vh[0]));
            a1 = fmaf(a1, alpha, w * float(vh[1]));
            m_max = m_new;
        }
        __syncthreads();
    }
    if constexpr (Splits == 1) {
        float inv_l = 1.0f / l_sum;
        size_t o_off = (size_t(tok) * num_q_heads + hq) * 128u + lane * 2u;
        out_bf16[o_off + 0] = f32_to_bf16_rtne(a0 * inv_l);
        out_bf16[o_off + 1] = f32_to_bf16_rtne(a1 * inv_l);
    } else {
        size_t p_idx = (size_t(tok) * num_q_heads + hq) * Splits + seg;
        if (lane == 0u) {
            pm[p_idx] = m_max;
            pl[p_idx] = l_sum;
        }
        float *dst = po + p_idx * 128u + lane * 2u;
        dst[0] = a0;
        dst[1] = a1;
    }
}

__global__ __launch_bounds__(64, 2)
void dflash_attn_splitk_reduce_bf16_kernel(const float *__restrict__ pm,
                                           const float *__restrict__ pl,
                                           const float *__restrict__ po, int splits,
                                           unsigned num_q_heads,
                                           uint16_t *__restrict__ out_bf16) {
    unsigned hq = blockIdx.x, tok = blockIdx.y, lane = threadIdx.x;
    size_t base = (size_t(tok) * num_q_heads + hq) * unsigned(splits);
    float m_all = -INFINITY;
    for (int s = int(lane); s < splits; s += 64)
        m_all = fmaxf(m_all, pm[base + s]);
#pragma unroll
    for (int d = 32; d > 0; d >>= 1)
        m_all = fmaxf(m_all, __shfl_xor(m_all, d, 64));
    float l_all = 0.0f, a0 = 0.0f, a1 = 0.0f;
    for (int s = 0; s < splits; ++s) {
        float m = pm[base + s];
        float w = (m == -INFINITY) ? 0.0f : exp2f(m - m_all);
        l_all += pl[base + s] * w;
        const float *p = po + (base + s) * 128u + lane * 2u;
        a0 += p[0] * w;
        a1 += p[1] * w;
    }
    float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    size_t o_off = (size_t(tok) * num_q_heads + hq) * 128u + lane * 2u;
    out_bf16[o_off + 0] = f32_to_bf16_rtne(a0 * inv_l);
    out_bf16[o_off + 1] = f32_to_bf16_rtne(a1 * inv_l);
}

inline void launch_dflash_attn_bf16(hipStream_t stream, const uint16_t *q_bf16,
                                    const uint16_t *k_ring, const uint16_t *v_ring,
                                    const uint16_t *k_draft, const uint16_t *v_draft,
                                    int ctx_len, int block_size, int window,
                                    unsigned num_q_heads, unsigned num_kv_heads,
                                    unsigned v_draft_stride, float scale,
                                    float *pm, float *pl, float *po, uint16_t *out_bf16,
                                    const int32_t *d_ctx_len = nullptr, int forced_splits = 0) {
    int ctx_count = (ctx_len < window) ? ctx_len : window;
    int total_keys = ctx_count + block_size;
    int splits = forced_splits ? forced_splits : dflash_attn_splits(total_keys);
    if ((num_q_heads == num_kv_heads * 4u) && pm && pl && po) {
        if (splits == 1) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(dflash_attn_gqa4_fdot2_kernel<1>),
                               dim3(num_kv_heads, block_size, 1), dim3(256), 0, stream,
                               q_bf16, k_ring, v_ring, k_draft, v_draft, ctx_len, block_size,
                               window, num_q_heads, num_kv_heads, v_draft_stride, scale,
                               pm, pl, po, out_bf16, d_ctx_len);
        } else if (splits == 8) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(dflash_attn_gqa4_fdot2_kernel<8>),
                               dim3(num_kv_heads, block_size, 8), dim3(256), 0, stream,
                               q_bf16, k_ring, v_ring, k_draft, v_draft, ctx_len, block_size,
                               window, num_q_heads, num_kv_heads, v_draft_stride, scale,
                               pm, pl, po, out_bf16, d_ctx_len);
            hipLaunchKernelGGL(dflash_attn_splitk_reduce_bf16_kernel,
                               dim3(num_q_heads, block_size), dim3(64), 0, stream,
                               pm, pl, po, 8, num_q_heads, out_bf16);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(dflash_attn_gqa4_fdot2_kernel<16>),
                               dim3(num_kv_heads, block_size, 16), dim3(256), 0, stream,
                               q_bf16, k_ring, v_ring, k_draft, v_draft, ctx_len, block_size,
                               window, num_q_heads, num_kv_heads, v_draft_stride, scale,
                               pm, pl, po, out_bf16, d_ctx_len);
            hipLaunchKernelGGL(dflash_attn_splitk_reduce_bf16_kernel,
                               dim3(num_q_heads, block_size), dim3(64), 0, stream,
                               pm, pl, po, 16, num_q_heads, out_bf16);
        }
        return;
    }
    hipLaunchKernelGGL(dflash_attn_bf16_kernel, dim3(num_q_heads, block_size), dim3(64), 0, stream,
                       q_bf16, k_ring, v_ring, k_draft, v_draft, ctx_len, block_size, window,
                       num_q_heads, num_kv_heads, scale, out_bf16);
}

// Paired-row BF16 SwiGLU (`gate_up` stores [gate_0, up_0, gate_1, up_1, ...]).
// Grid: (ceil(inter / 256), m), Block: 256.
__launch_bounds__(256)
__global__ void dflash_swiglu_bf16_kernel(const uint16_t *gate_up_bf16, unsigned inter,
                                          uint16_t *out_bf16) {
    unsigned c = blockIdx.x * 256u + threadIdx.x;
    unsigned tok = blockIdx.y;
    if (c >= inter)
        return;
    size_t base = size_t(tok) * inter * 2u + size_t(c) * 2u;
    float g = bf16_to_f32_dev(gate_up_bf16[base]);
    float u = bf16_to_f32_dev(gate_up_bf16[base + 1u]);
    float gc = fminf(fmaxf(g, -40.0f), 40.0f);
    float sig = 1.0f / (1.0f + expf(-gc));
    out_bf16[size_t(tok) * inter + c] = f32_to_bf16_rtne(g * sig * u);
}

// BF16 elementwise residual add: dst = bf16(dst + delta).
__launch_bounds__(256)
__global__ void dflash_add_bf16_kernel(uint16_t *dst_bf16, const uint16_t *delta_bf16,
                                       size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        float s = bf16_to_f32_dev(dst_bf16[i]) + bf16_to_f32_dev(delta_bf16[i]);
        dst_bf16[i] = f32_to_bf16_rtne(s);
    }
}

// Wave64 deterministic top-1 reduction (higher logit wins, exact tie prefers lower ID).
__device__ __forceinline__ void dflash_wave_argmax64(float &val, int32_t &id) {
#pragma unroll
    for (int d = 32; d > 0; d >>= 1) {
        float ov = __shfl_down(val, d, 64);
        int32_t oi = __shfl_down(id, d, 64);
        if (dflash_cand_better_dev(ov, oi, val, id)) {
            val = ov;
            id = oi;
        }
    }
}

// Stage 1 top-16 candidate extraction over vocab chunks: each block finds top-16 over its slice.
// Uses Wave64 shuffle reduction + 4-wave LDS merge (2 barriers per k instead of 9).
// Grid: (kChunks, slots), Block: 256.
template <int TopK = 16>
__launch_bounds__(256)
__global__ void dflash_topk_stage1_kernel(const float *logits, unsigned vocab, float *tmp_vals,
                                          int32_t *tmp_ids) {
    unsigned chunk = blockIdx.x;
    unsigned nchunks = gridDim.x;
    unsigned slot = blockIdx.y;
    unsigned tid = threadIdx.x;
    unsigned wave = tid >> 6;
    unsigned lane = tid & 63u;

    unsigned per_chunk = (vocab + nchunks - 1u) / nchunks;
    unsigned c_beg = chunk * per_chunk;
    unsigned c_end = min(vocab, c_beg + per_chunk);
    const float *row = logits + size_t(slot) * vocab;

    constexpr int MaxPerThr = 16;
    float local_v[MaxPerThr];
    int32_t local_id[MaxPerThr];
    int n_loc = 0;
    for (unsigned idx = c_beg + tid; idx < c_end; idx += 256u) {
        local_v[n_loc] = row[idx];
        local_id[n_loc] = int32_t(idx);
        ++n_loc;
    }

    __shared__ float sw_val[4];
    __shared__ int32_t sw_id[4];
    size_t out_base = (size_t(slot) * nchunks + chunk) * unsigned(TopK);

    for (int k = 0; k < TopK; ++k) {
        float bv = -FLT_MAX;
        int32_t bi = 0x7fffffff;
        int bpos = -1;
        for (int i = 0; i < n_loc; ++i) {
            if (dflash_cand_better_dev(local_v[i], local_id[i], bv, bi)) {
                bv = local_v[i];
                bi = local_id[i];
                bpos = i;
            }
        }
        dflash_wave_argmax64(bv, bi);
        if (lane == 0u) {
            sw_val[wave] = bv;
            sw_id[wave] = bi;
        }
        __syncthreads();

        if (tid == 0u) {
            float fv = sw_val[0];
            int32_t fi = sw_id[0];
#pragma unroll
            for (unsigned w = 1u; w < 4u; ++w) {
                if (dflash_cand_better_dev(sw_val[w], sw_id[w], fv, fi)) {
                    fv = sw_val[w];
                    fi = sw_id[w];
                }
            }
            sw_id[0] = fi;
            tmp_vals[out_base + k] = fv;
            tmp_ids[out_base + k] = fi;
        }
        __syncthreads();
        int32_t winner_id = sw_id[0];
        if (bpos >= 0 && local_id[bpos] == winner_id)
            local_v[bpos] = -FLT_MAX;
    }
}

// Parallel stage 2 top-16 merge: one block per draft slot using Wave64 shuffle reduction.
// Grid: (slots), Block: 256.
template <int TopK = 16>
__launch_bounds__(256)
__global__ void dflash_topk_stage2_merge_kernel(const float *tmp_vals, const int32_t *tmp_ids,
                                                unsigned nchunks, float *out_unary_logits,
                                                int32_t *out_cand_ids) {
    unsigned slot = blockIdx.x;
    unsigned tid = threadIdx.x;
    unsigned wave = tid >> 6;
    unsigned lane = tid & 63u;
    unsigned total = nchunks * unsigned(TopK);
    size_t base = size_t(slot) * total;

    constexpr int MaxCand = 8;
    float lv[MaxCand];
    int32_t li[MaxCand];
    int n_loc = 0;
    for (unsigned i = tid; i < total; i += 256u) {
        lv[n_loc] = tmp_vals[base + i];
        li[n_loc] = tmp_ids[base + i];
        ++n_loc;
    }

    __shared__ float sw_val[4];
    __shared__ int32_t sw_id[4];
    size_t out_base = size_t(slot) * unsigned(TopK);

    for (int k = 0; k < TopK; ++k) {
        float bv = -FLT_MAX;
        int32_t bi = 0x7fffffff;
        int bpos = -1;
        for (int i = 0; i < n_loc; ++i) {
            if (dflash_cand_better_dev(lv[i], li[i], bv, bi)) {
                bv = lv[i];
                bi = li[i];
                bpos = i;
            }
        }
        dflash_wave_argmax64(bv, bi);
        if (lane == 0u) {
            sw_val[wave] = bv;
            sw_id[wave] = bi;
        }
        __syncthreads();

        if (tid == 0u) {
            float fv = sw_val[0];
            int32_t fi = sw_id[0];
#pragma unroll
            for (unsigned w = 1u; w < 4u; ++w) {
                if (dflash_cand_better_dev(sw_val[w], sw_id[w], fv, fi)) {
                    fv = sw_val[w];
                    fi = sw_id[w];
                }
            }
            sw_id[0] = fi;
            out_unary_logits[out_base + k] = fv;
            out_cand_ids[out_base + k] = fi;
        }
        __syncthreads();
        int32_t win = sw_id[0];
        if (bpos >= 0 && li[bpos] == win)
            lv[bpos] = -FLT_MAX;
    }
}

// Fast CandidateSelector sequential walk (Rank == 256): computes all TopK Wave64 dot products
// without inner-loop barriers (only 2 __syncthreads() per slot instead of 144).
// Grid: (1), Block: 256.
template <int TopK = 16>
__launch_bounds__(256)
__global__ void dflash_selector_walk_kernel(const int32_t *cand_ids, const float *unary_logits,
                                            unsigned slots, int32_t anchor_token,
                                            const uint16_t *h_sel_bf16,
                                            const uint16_t *pred_codebook_bf16,
                                            const uint16_t *succ_codebook_bf16, unsigned rank,
                                            int32_t *out_draft_ids,
                                            const int32_t *d_anchor_ptr = nullptr) {
    unsigned tid = threadIdx.x;
    unsigned wave = tid >> 6;
    unsigned lane = tid & 63u;

    __shared__ float s_wave[TopK][4];
    __shared__ int32_t prev_token;

    if (tid == 0u)
        prev_token = d_anchor_ptr ? d_anchor_ptr[0] : anchor_token;
    __syncthreads();

    for (unsigned s = 0; s < slots; ++s) {
        size_t sbase = size_t(s) * unsigned(TopK);
        float pv = bf16_to_f32_dev(pred_codebook_bf16[size_t(prev_token) * rank + tid]) *
                   bf16_to_f32_dev(h_sel_bf16[size_t(s) * rank + tid]);
#pragma unroll
        for (int k = 0; k < TopK; ++k) {
            int32_t cid = cand_ids[sbase + k];
            float p = pv * bf16_to_f32_dev(succ_codebook_bf16[size_t(cid) * rank + tid]);
#pragma unroll
            for (int d = 32; d > 0; d >>= 1)
                p += __shfl_down(p, d, 64);
            if (lane == 0u)
                s_wave[k][wave] = p;
        }
        __syncthreads();

        if (wave == 0u) {
            float sc = -FLT_MAX;
            int32_t idx = 0x7fffffff;
            if (lane < unsigned(TopK)) {
                sc = unary_logits[sbase + lane] + s_wave[lane][0] + s_wave[lane][1] +
                     s_wave[lane][2] + s_wave[lane][3];
                idx = int32_t(lane);
            }
#pragma unroll
            for (int d = 8; d > 0; d >>= 1) {
                float ov = __shfl_down(sc, d, 64);
                int32_t oi = __shfl_down(idx, d, 64);
                if (dflash_cand_better_dev(ov, oi, sc, idx)) {
                    sc = ov;
                    idx = oi;
                }
            }
            if (lane == 0u) {
                int32_t chosen = cand_ids[sbase + idx];
                prev_token = chosen;
                out_draft_ids[s] = chosen;
            }
        }
        __syncthreads();
    }
}

// Legacy combined Stage 2 kernel retained for compatibility.
// Grid: (1), Block: 256.
template <int TopK = 16>
__launch_bounds__(256)
__global__ void dflash_topk_merge_and_select_kernel(
    const float *tmp_vals, const int32_t *tmp_ids, unsigned nchunks, unsigned slots,
    int32_t anchor_token, const uint16_t *h_sel_bf16, const uint16_t *pred_codebook_bf16,
    const uint16_t *succ_codebook_bf16, unsigned rank, int32_t *out_cand_ids,
    float *out_unary_logits, int32_t *out_draft_ids, const int32_t *d_anchor_ptr = nullptr) {
    unsigned tid = threadIdx.x;
    unsigned total = nchunks * unsigned(TopK);

    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    __shared__ float cand_logits[TopK];
    __shared__ int32_t cand_tok[TopK];
    __shared__ float partial[256];
    __shared__ int32_t prev_token;

    if (tid == 0)
        prev_token = d_anchor_ptr ? d_anchor_ptr[0] : anchor_token;
    __syncthreads();

    for (unsigned s = 0; s < slots; ++s) {
        size_t base = size_t(s) * total;
        constexpr int MaxCand = 8;
        float lv[MaxCand];
        int32_t li[MaxCand];
        int n_loc = 0;
        for (unsigned i = tid; i < total; i += 256u) {
            lv[n_loc] = tmp_vals[base + i];
            li[n_loc] = tmp_ids[base + i];
            ++n_loc;
        }
        for (int k = 0; k < TopK; ++k) {
            float bv = -FLT_MAX;
            int32_t bi = 0x7fffffff;
            int bpos = -1;
            for (int i = 0; i < n_loc; ++i) {
                if (dflash_cand_better_dev(lv[i], li[i], bv, bi)) {
                    bv = lv[i];
                    bi = li[i];
                    bpos = i;
                }
            }
            s_val[tid] = bv;
            s_id[tid] = bi;
            __syncthreads();
            for (unsigned stride = 128u; stride > 0u; stride >>= 1u) {
                if (tid < stride) {
                    float ov = s_val[tid + stride];
                    int32_t oi = s_id[tid + stride];
                    if (dflash_cand_better_dev(ov, oi, s_val[tid], s_id[tid])) {
                        s_val[tid] = ov;
                        s_id[tid] = oi;
                    }
                }
                __syncthreads();
            }
            int32_t win = s_id[0];
            if (tid == 0) {
                cand_logits[k] = s_val[0];
                cand_tok[k] = win;
                if (out_unary_logits)
                    out_unary_logits[size_t(s) * unsigned(TopK) + k] = s_val[0];
                if (out_cand_ids)
                    out_cand_ids[size_t(s) * unsigned(TopK) + k] = win;
            }
            if (bpos >= 0 && li[bpos] == win)
                lv[bpos] = -FLT_MAX;
            __syncthreads();
        }

        // Sequential edge scoring across rank = 256 (`tid` = coordinate index).
        float pv = bf16_to_f32_dev(pred_codebook_bf16[size_t(prev_token) * rank + tid]) *
                   bf16_to_f32_dev(h_sel_bf16[size_t(s) * rank + tid]);
        float best_score = -FLT_MAX;
        int32_t best_tok = cand_tok[0];
        for (int k = 0; k < TopK; ++k) {
            int32_t cid = cand_tok[k];
            float sv = bf16_to_f32_dev(succ_codebook_bf16[size_t(cid) * rank + tid]);
            partial[tid] = pv * sv;
            __syncthreads();
            for (unsigned stride = 128u; stride > 0u; stride >>= 1u) {
                if (tid < stride)
                    partial[tid] += partial[tid + stride];
                __syncthreads();
            }
            if (tid == 0) {
                float sc = cand_logits[k] + partial[0];
                if (sc > best_score) {
                    best_score = sc;
                    best_tok = cid;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            prev_token = best_tok;
            out_draft_ids[s] = best_tok;
        }
        __syncthreads();
    }
}

// Copy target hidden state `d_x [m, hidden]` -> BF16 tap slice `d_taps_out [m, num_taps, hidden]`.
__launch_bounds__(256)
__global__ void dflash_capture_tap_bf16_kernel(const float *d_x, unsigned m, unsigned hidden,
                                               unsigned tap_idx, unsigned num_taps,
                                               uint16_t *d_taps_out) {
    unsigned ch = blockIdx.x * 256u + threadIdx.x;
    unsigned tok = blockIdx.y;
    if (tok >= m || ch >= hidden)
        return;
    float v = d_x[size_t(tok) * hidden + ch];
    size_t dst_off = (size_t(tok) * num_taps + tap_idx) * hidden + ch;
    d_taps_out[dst_off] = f32_to_bf16_rtne(v);
}

// Copy GPU batch logits argmax (`m` rows of `[vocab]`) in a single multi-row pass via stage1+stage2.
// Caller runs stage1 per row and stage2 per row (small kernel, avoids vocab D2H).
__launch_bounds__(256)
__global__ void dflash_batch_argmax_stage1_kernel(const float *logits, unsigned vocab,
                                                  float *tmp_vals, int32_t *tmp_ids) {
    unsigned chunk = blockIdx.x;
    unsigned nchunks = gridDim.x;
    unsigned row = blockIdx.y;
    unsigned tid = threadIdx.x;
    unsigned per_chunk = (vocab + nchunks - 1u) / nchunks;
    unsigned c_beg = chunk * per_chunk;
    unsigned c_end = min(vocab, c_beg + per_chunk);
    const float *lp = logits + size_t(row) * vocab;

    float bv = -FLT_MAX;
    int32_t bi = 0x7fffffff;
    for (unsigned idx = c_beg + tid; idx < c_end; idx += 256u) {
        float v = lp[idx];
        if (dflash_cand_better_dev(v, int32_t(idx), bv, bi)) {
            bv = v;
            bi = int32_t(idx);
        }
    }
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    sv[tid] = bv;
    si[tid] = bi;
    __syncthreads();
    for (unsigned s = 128u; s > 0u; s >>= 1u) {
        if (tid < s && dflash_cand_better_dev(sv[tid + s], si[tid + s], sv[tid], si[tid])) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        size_t o = size_t(row) * nchunks + chunk;
        tmp_vals[o] = sv[0];
        tmp_ids[o] = si[0];
    }
}

__launch_bounds__(256)
__global__ void dflash_batch_argmax_stage2_kernel(const float *tmp_vals, const int32_t *tmp_ids,
                                                  unsigned nchunks, int32_t *out_ids) {
    unsigned row = blockIdx.y;
    unsigned tid = threadIdx.x;
    size_t base = size_t(row) * nchunks;
    float bv = -FLT_MAX;
    int32_t bi = 0x7fffffff;
    for (unsigned i = tid; i < nchunks; i += 256u) {
        float v = tmp_vals[base + i];
        int32_t id = tmp_ids[base + i];
        if (dflash_cand_better_dev(v, id, bv, bi)) {
            bv = v;
            bi = id;
        }
    }
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    sv[tid] = bv;
    si[tid] = bi;
    __syncthreads();
    for (unsigned s = 128u; s > 0u; s >>= 1u) {
        if (tid < s && dflash_cand_better_dev(sv[tid + s], si[tid + s], sv[tid], si[tid])) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0)
        out_ids[row] = si[0];
}

// Backup target SWA FP16 ring slots (`78` K/V arrays = 39 local layers * 2, `128` uint32 per slot).
// Grid: (count, 78), Block: 128.
__launch_bounds__(128)
__global__ void dflash_backup_swa_slots_kernel(const uint32_t *kv_local_base,
                                               size_t layer_stride_u32, int pos_base, int ring,
                                               uint32_t *backup) {
    unsigned j = blockIdx.x;
    unsigned lv = blockIdx.y;
    unsigned count = gridDim.x;
    unsigned lane = threadIdx.x;
    unsigned slot = unsigned((pos_base + int(j)) % ring);
    size_t src = size_t(lv) * layer_stride_u32 + size_t(slot) * 128u + lane;
    size_t dst = (size_t(lv) * count + j) * 128u + lane;
    backup[dst] = kv_local_base[src];
}

// Restore rejected target SWA FP16 ring slots `[start_j .. count - 1]`.
// Grid: (count - start_j, 78), Block: 128.
__launch_bounds__(128)
__global__ void dflash_restore_swa_slots_kernel(uint32_t *kv_local_base,
                                                size_t layer_stride_u32, int pos_base, int start_j,
                                                int count, int ring, const uint32_t *backup) {
    unsigned j = unsigned(start_j) + blockIdx.x;
    unsigned lv = blockIdx.y;
    unsigned lane = threadIdx.x;
    unsigned slot = unsigned((pos_base + int(j)) % ring);
    size_t dst = size_t(lv) * layer_stride_u32 + size_t(slot) * 128u + lane;
    size_t src = (size_t(lv) * unsigned(count) + j) * 128u + lane;
    kv_local_base[dst] = backup[src];
}

#endif // __HIPCC__

} // namespace muse
