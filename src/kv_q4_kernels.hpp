#pragma once
#include "attention_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace muse {

constexpr int kKvQ4GroupSize = 32;
constexpr int kKvQ4GroupsPerHead = kHeadDim / kKvQ4GroupSize; // 4
constexpr float kKvQ4MinScale = 5.960464477539063e-08f;     // 2^-24

struct alignas(4) KvQ4Group {
    uint32_t codes[4];
    uint16_t scale_bits;
    uint16_t offset_bits;
};
static_assert(sizeof(KvQ4Group) == 20, "KvQ4Group must be exactly 20 bytes");
static_assert(alignof(KvQ4Group) == 4);

constexpr size_t kKvQ4BytesPerTokenKV = size_t(kNumKVHeads) * kKvQ4GroupsPerHead * sizeof(KvQ4Group); // 160 B

inline uint16_t host_f32_to_f16_rtne(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = int32_t((u >> 23) & 0xFFu);
    uint32_t mant = u & 0x7FFFFFu;
    if (exp == 255) {
        if (mant == 0)
            return uint16_t(sign | 0x7C00u);
        uint16_t nan_m = uint16_t(mant >> 13);
        return uint16_t(sign | 0x7C00u | (nan_m ? nan_m : 1u));
    }
    int32_t new_exp = exp - 127 + 15;
    if (new_exp >= 31)
        return uint16_t(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10)
            return uint16_t(sign);
        uint32_t m = (mant | 0x800000u);
        int shift = 14 - new_exp; // 14 .. 24
        uint32_t frac = m & ((1u << shift) - 1u);
        uint32_t half_bit = 1u << (shift - 1);
        uint32_t res = m >> shift;
        if (frac > half_bit || (frac == half_bit && (res & 1u)))
            ++res;
        return uint16_t(sign | res);
    }
    uint32_t frac = mant & 0x1FFFu;
    uint32_t res = (uint32_t(new_exp) << 10) | (mant >> 13);
    if (frac > 0x1000u || (frac == 0x1000u && (res & 1u)))
        ++res;
    return uint16_t(sign | res);
}

inline float host_f16_to_f32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFu;
            u = sign | (uint32_t(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline void kv_q4_quantize_group(const float x[kKvQ4GroupSize], KvQ4Group &out) {
    float lo = x[0], hi = x[0];
    for (int i = 1; i < kKvQ4GroupSize; ++i) {
        lo = std::fmin(lo, x[i]);
        hi = std::fmax(hi, x[i]);
    }
    if (!std::isfinite(lo) || !std::isfinite(hi)) {
        lo = 0.0f;
        hi = 0.0f;
    }
    float diff = hi - lo;
    float span = (diff > 0.0f) ? diff : std::fabs(hi);
    float raw_s = std::min(std::max(span / 15.0f, kKvQ4MinScale), 65504.0f);
    uint16_t s_bits = host_f32_to_f16_rtne(raw_s);
    float s = host_f16_to_f32(s_bits);
    float min_s_for_offset = std::fabs(lo) / 65000.0f;
    if (std::isfinite(min_s_for_offset) && min_s_for_offset > s) {
        s_bits = host_f32_to_f16_rtne(std::min(min_s_for_offset, 65504.0f));
        s = host_f16_to_f32(s_bits);
    }
    if (std::fabs(lo / s) > 65504.0f && s_bits < 0x7BFFu) {
        s_bits = uint16_t(s_bits + 1u);
        s = host_f16_to_f32(s_bits);
    }
    float raw_o = std::min(std::max(lo / s, -65504.0f), 65504.0f);
    uint16_t o_bits = host_f32_to_f16_rtne(raw_o);
    float o = host_f16_to_f32(o_bits);

    out.codes[0] = out.codes[1] = out.codes[2] = out.codes[3] = 0u;
    out.scale_bits = s_bits;
    out.offset_bits = o_bits;
    for (int i = 0; i < kKvQ4GroupSize; ++i) {
        float qf = std::nearbyint(x[i] / s - o); // FE_TONEAREST default RTNE
        int q = std::isfinite(qf) ? int(std::min(std::max(qf, 0.0f), 15.0f)) : 0;
        out.codes[i >> 3] |= uint32_t(q) << ((i & 7) * 4);
    }
}

inline void kv_q4_dequantize_group(const KvQ4Group &in, float out[kKvQ4GroupSize]) {
    float s = host_f16_to_f32(in.scale_bits);
    float o = host_f16_to_f32(in.offset_bits);
    for (int i = 0; i < kKvQ4GroupSize; ++i) {
        uint32_t q = (in.codes[i >> 3] >> ((i & 7) * 4)) & 0xFu;
        out[i] = (float(q) + o) * s;
    }
}

#ifdef __HIPCC__

__device__ __forceinline__ float kv_q4_dequant_elem(const KvQ4Group &g, int elem) {
    __half hs, ho;
    __builtin_memcpy(&hs, &g.scale_bits, sizeof(hs));
    __builtin_memcpy(&ho, &g.offset_bits, sizeof(ho));
    uint32_t q = (g.codes[elem >> 3] >> ((elem & 7) * 4)) & 0xFu;
    return (float(q) + __half2float(ho)) * __half2float(hs);
}

// Quantize 32 values across one half-wave (32 contiguous lanes) into one KvQ4Group.
__device__ __forceinline__ void quantize_store_q4_halfwave(float val, KvQ4Group *dst) {
    int lane32 = int(threadIdx.x) & 31;
    float lo = val;
    float hi = val;
    lo = fminf(lo, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(lo), 0xB1, 0xf, 0xf, true)));
    hi = fmaxf(hi, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(hi), 0xB1, 0xf, 0xf, true)));
    lo = fminf(lo, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(lo), 0x4E, 0xf, 0xf, true)));
    hi = fmaxf(hi, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(hi), 0x4E, 0xf, 0xf, true)));
    lo = fminf(lo, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(lo), 31 | (4 << 10))));
    hi = fmaxf(hi, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(hi), 31 | (4 << 10))));
    lo = fminf(lo, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(lo), 0x128, 0xf, 0xf, true)));
    hi = fmaxf(hi, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(hi), 0x128, 0xf, 0xf, true)));
    lo = fminf(lo, __shfl_xor(lo, 16, 32));
    hi = fmaxf(hi, __shfl_xor(hi, 16, 32));

    if (!isfinite(lo) || !isfinite(hi)) {
        lo = 0.0f;
        hi = 0.0f;
    }
    float diff = hi - lo;
    float span = (diff > 0.0f) ? diff : fabsf(hi);
    float raw_s = fminf(fmaxf(span / 15.0f, kKvQ4MinScale), 65504.0f);
    __half h_scale = __float2half(raw_s);
    float s = __half2float(h_scale);
    float min_s_for_offset = fabsf(lo) / 65000.0f;
    if (isfinite(min_s_for_offset) && min_s_for_offset > s) {
        h_scale = __float2half(fminf(min_s_for_offset, 65504.0f));
        s = __half2float(h_scale);
    }
    if (fabsf(lo / s) > 65504.0f) {
        uint16_t sb = 0;
        __builtin_memcpy(&sb, &h_scale, sizeof(sb));
        if (sb < 0x7BFFu) {
            sb = uint16_t(sb + 1u);
            __builtin_memcpy(&h_scale, &sb, sizeof(sb));
            s = __half2float(h_scale);
        }
    }
    __half h_offset = __float2half(fminf(fmaxf(lo / s, -65504.0f), 65504.0f));
    float o = __half2float(h_offset);

    float qf = rintf(val / s - o);
    int qi = isfinite(qf) ? int(fminf(fmaxf(qf, 0.0f), 15.0f)) : 0;

    uint32_t word = uint32_t(qi) << ((lane32 & 7) * 4);
    word |= uint32_t(__builtin_amdgcn_mov_dpp(int(word), 0xB1, 0xf, 0xf, true));
    word |= uint32_t(__builtin_amdgcn_mov_dpp(int(word), 0x4E, 0xf, 0xf, true));
    word |= uint32_t(__builtin_amdgcn_ds_swizzle(int(word), 31 | (4 << 10)));
    if ((lane32 & 7) == 0)
        dst->codes[lane32 >> 3] = word;
    if (lane32 == 0) {
        __builtin_memcpy(&dst->scale_bits, &h_scale, sizeof(uint16_t));
        __builtin_memcpy(&dst->offset_bits, &h_offset, sizeof(uint16_t));
    }
}

__device__ __forceinline__ void qkv_norm_kv_write_global_q4_impl(
    const float *qkvg, float *q_out, KvQ4Group *k_cache, KvQ4Group *v_cache, int pos, int tok) {
    int bid = blockIdx.x;
    int j = threadIdx.x; // 0..63
    const float *row = qkvg + size_t(tok) * kQkvgCols;

    if (bid >= 34) {
        int kv_h = bid - 34;
        const float *v_in = row + 4096 + 256 + kv_h * kHeadDim;
        KvQ4Group *v_dst = v_cache + (size_t(pos) * kNumKVHeads + kv_h) * kKvQ4GroupsPerHead;
        int half = j >> 5;
        quantize_store_q4_halfwave(v_in[j], v_dst + half);
        quantize_store_q4_halfwave(v_in[j + 64], v_dst + 2 + half);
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

    if (is_q) {
        float *dst = q_out + (size_t(tok) * kNumQHeads + head) * kHeadDim;
        dst[j] = a;
        dst[j + 64] = b;
    } else {
        KvQ4Group *k_dst = k_cache + (size_t(pos) * kNumKVHeads + head) * kKvQ4GroupsPerHead;
        int half = j >> 5;
        quantize_store_q4_halfwave(a, k_dst + half);
        quantize_store_q4_halfwave(b, k_dst + 2 + half);
    }
}

__global__ void qkv_norm_kv_write_global_q4(const float *qkvg, float *q_out, KvQ4Group *k_cache,
                                            KvQ4Group *v_cache, int pos_base, int m) {
    int tok = blockIdx.y;
    if (tok >= m || threadIdx.x >= 64)
        return;
    qkv_norm_kv_write_global_q4_impl(qkvg, q_out, k_cache, v_cache, pos_base + tok, tok);
}

__global__ void qkv_norm_kv_write_global_q4_devpos(const float *qkvg, float *q_out,
                                                   KvQ4Group *k_cache, KvQ4Group *v_cache,
                                                   const int32_t *d_pos) {
    if (threadIdx.x >= 64)
        return;
    qkv_norm_kv_write_global_q4_impl(qkvg, q_out, k_cache, v_cache, *d_pos + int(blockIdx.y), int(blockIdx.y));
}

// Global NoPE GQA attention reading shared fractional Q4 group-32 tiles into LDS.
template <int HeadsPerBlock>
__device__ __forceinline__ void attention_global_q4_impl(
    const float *q, const KvQ4Group *k_cache, const KvQ4Group *v_cache, const float *qkvg_for_gate,
    float *out, float *partial_m, float *partial_l, float *partial_o, int pos, int tok, int slots,
    int splits) {
    static_assert(HeadsPerBlock == 1 || HeadsPerBlock == 2 || HeadsPerBlock == 4 ||
                  HeadsPerBlock == 8);
    int wave = threadIdx.x / 64;
    int j = threadIdx.x % 64;
    int head = blockIdx.x * HeadsPerBlock + wave;
    int seg = blockIdx.z;
    if (head >= kNumQHeads)
        return;

    int kv_h = head / (kNumQHeads / kNumKVHeads);
    KeyRanges ranges = key_ranges(pos, slots, false, seg, splits);

    const float *q_ptr = q + (size_t(tok) * kNumQHeads + head) * kHeadDim;
    float q0 = q_ptr[j] * kInvSqrtHeadDim;
    float q1 = q_ptr[j + 64] * kInvSqrtHeadDim;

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

            // Cooperatively dequantize `count * 128` elements for K and V into LDS once!
            int total_elems = count * kHeadDim;
            for (int idx = threadIdx.x; idx < total_elems; idx += HeadsPerBlock * 64) {
                int t = idx / kHeadDim;
                int d = idx % kHeadDim;
                int g = d >> 5;
                int elem = d & 31;
                int slot = span.first + off + t;
                size_t grp_idx = (size_t(slot) * kNumKVHeads + kv_h) * kKvQ4GroupsPerHead + g;
                k_lds[t][d] = kv_q4_dequant_elem(k_cache[grp_idx], elem);
                v_lds[t][d] = kv_q4_dequant_elem(v_cache[grp_idx], elem);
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
            const float *gate =
                qkvg_for_gate + size_t(tok) * kQkvgCols + 4096 + 512 + head * kHeadDim;
            o0 *= 1.0f / (1.0f + expf(-gate[j]));
            o1 *= 1.0f / (1.0f + expf(-gate[j + 64]));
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
__global__ void attention_global_q4(const float *q, const KvQ4Group *k_cache,
                                    const KvQ4Group *v_cache, const float *qkvg_for_gate,
                                    float *out, float *partial_m, float *partial_l,
                                    float *partial_o, int pos_base, int m, int slots, int splits) {
    int tok = blockIdx.y;
    if (tok >= m)
        return;
    attention_global_q4_impl<HeadsPerBlock>(q, k_cache, v_cache, qkvg_for_gate, out, partial_m,
                                            partial_l, partial_o, pos_base + tok, tok, slots,
                                            splits);
}

#endif // __HIPCC__

} // namespace muse
