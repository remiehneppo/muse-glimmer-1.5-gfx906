#pragma once
#include "kv_q4_kernels.hpp"
#include <type_traits>

#ifdef __HIPCC__
namespace muse {

// A subgroup reads a whole key. Each FP16 lane owns 8 components, each
// Q4 lane owns half of one 32-component group. For Q4, factor the common
// scale and offset out of the dot product and the weighted V accumulation.
using WaveHalf2 = _Float16 __attribute__((ext_vector_type(2)));

// A single half loses too much precision after Q normalization and RoPE.
// Keep the rounding residual as a second half for the paired dot.
struct WaveQueryPair {
    WaveHalf2 hi, lo;

    __device__ void set(int i, float x) {
        hi[i] = _Float16(x);
        lo[i] = _Float16(x - float(hi[i]));
    }

    __device__ float dot(WaveHalf2 k, float s) const {
        s = __builtin_amdgcn_fdot2(hi, k, s, false);
        return __builtin_amdgcn_fdot2(lo, k, s, false);
    }
};

struct WaveHalf {
    __half2 h[4];

    __device__ void load(const __half *cache, int row, int lane) {
        __builtin_memcpy(h, __builtin_assume_aligned(cache + row * kHeadDim + lane * 8, 16), 16);
    }

    __device__ float dot(const float *q, float) const {
        float s = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __half22float2(h[i]);
            s = fmaf(q[2 * i], f.x, s);
            s = fmaf(q[2 * i + 1], f.y, s);
        }
        return s;
    }

    __device__ float dot(const WaveQueryPair *q, float) const {
        float s = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            WaveHalf2 k;
            __builtin_memcpy(&k, &h[i], sizeof(k));
            s = q[i].dot(k, s);
        }
        return s;
    }

    __device__ void add(float p, float *acc, float &) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __half22float2(h[i]);
            acc[2 * i] = fmaf(p, f.x, acc[2 * i]);
            acc[2 * i + 1] = fmaf(p, f.y, acc[2 * i + 1]);
        }
    }
};

template <bool Packed> struct WaveQ4 {
    uint32_t codes[2];
    __half2 meta;

    __device__ void load(const KvQ4Group *cache, int row, int lane) {
        const auto &g = cache[row * kKvQ4GroupsPerHead + lane / 2];
        __builtin_memcpy(codes, g.codes + (lane % 2) * 2, sizeof(codes));
        __builtin_memcpy(&meta, reinterpret_cast<const char *>(&g) + offsetof(KvQ4Group, scale_bits),
                         sizeof(meta));
    }

    __device__ float code(int i) const {
        if constexpr (!Packed)
            return float((codes[i / 8] >> (4 * (i % 8))) & 15u);
        // Unpack four nibbles at once into byte lanes. gfx906 converts any byte
        // directly to FP32, so all four conversions share one masked word.
        uint32_t bytes = (codes[i / 8] >> ((i & 1) * 4)) & 0x0f0f0f0fu;
        float x;
        switch ((i / 2) & 3) {
        case 0: asm("v_cvt_f32_ubyte0 %0, %1" : "=v"(x) : "v"(bytes)); break;
        case 1: asm("v_cvt_f32_ubyte1 %0, %1" : "=v"(x) : "v"(bytes)); break;
        case 2: asm("v_cvt_f32_ubyte2 %0, %1" : "=v"(x) : "v"(bytes)); break;
        default: asm("v_cvt_f32_ubyte3 %0, %1" : "=v"(x) : "v"(bytes)); break;
        }
        return x;
    }

    __device__ float dot(const float *q, float q_sum) const {
        float s = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i)
            s = fmaf(q[i], code(i), s);
        float2 so = __half22float2(meta);
        return fmaf(so.y, q_sum, s) * so.x;
    }

    __device__ void add(float p, float *acc, float &offset) const {
        float2 so = __half22float2(meta);
        float ps = p * so.x;
        offset = fmaf(ps, so.y, offset);
#pragma unroll
        for (int i = 0; i < 16; ++i)
            acc[i] = fmaf(ps, code(i), acc[i]);
    }
};

// XOR 4 uses DS swizzle, XOR 2 and 1 permute lanes inside each quad.
__device__ inline float sum_eight_score(float x) {
    x += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 31 | (4 << 10)));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x4e, 15, 15, true));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0xb1, 15, 15, true));
    return x;
}

__device__ inline float sum_half_score(float x) {
    // XOR 8 is a half-row rotation in each 16-lane subgroup.
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x128, 15, 15, true));
    return sum_eight_score(x);
}

// A Wave64 processes one partition. Adjacent heads reuse K/V within a KV head.
template <typename KV, int Heads = 1, bool Paired = false>
__global__ __launch_bounds__(64, 2) void wave_attention(
    const float *__restrict__ q, const KV *__restrict__ keys, const KV *__restrict__ values,
    float *__restrict__ pm, float *__restrict__ pl, float *__restrict__ po, int pos,
    const int32_t *device_pos, int slots, bool local, int splits) {
    constexpr float log2e = 1.44269504089f, ln2 = 0.69314718056f;
    constexpr bool q4 = std::is_same_v<KV, KvQ4Group>;
    using Vector = std::conditional_t<q4, WaveQ4<Heads == 2>, WaveHalf>;
    constexpr int lanes = q4 ? 8 : 16, width = kHeadDim / lanes, stride = 64 / lanes;
    static_assert(Heads == 1 || Heads == 2 || (!q4 && Heads == 4));
    static_assert((kNumQHeads / kNumKVHeads) % Heads == 0);
    int head_base = blockIdx.x * Heads, seg = blockIdx.z, lane = threadIdx.x % lanes;
    int kv_head = head_base / (kNumQHeads / kNumKVHeads);
    auto ranges = key_ranges(device_pos ? *device_pos : pos, slots, local, seg, splits);

    static_assert(!Paired || (!q4 && Heads > 1));
    using Query = std::conditional_t<Paired, WaveQueryPair, float>;
    Query query[Heads][Paired ? width / 2 : width];
    float q_sum[Heads] = {};
#pragma unroll
    for (int g = 0; g < Heads; ++g) {
#pragma unroll
        for (int i = 0; i < width; ++i) {
            float x = q[(head_base + g) * kHeadDim + lane * width + i] * (kInvSqrtHeadDim * log2e);
            if constexpr (Paired) {
                query[g][i / 2].set(i % 2, x);
            } else {
                query[g][i] = x;
                q_sum[g] += x;
            }
        }
    }
    float acc[Heads][width] = {};
    float peak[Heads], sum[Heads] = {}, offset[Heads] = {};
#pragma unroll
    for (int g = 0; g < Heads; ++g)
        peak[g] = -INFINITY;

    auto update = [&]<int Tile>(int slot) {
        Vector k[Tile], v[Tile];
        float score[Heads][Tile];
#pragma unroll
        for (int u = 0; u < Tile; ++u) {
            int row = (slot + u * stride) * kNumKVHeads + kv_head;
            k[u].load(keys, row, lane);
            v[u].load(values, row, lane);
        }
#pragma unroll
        for (int u = 0; u < Tile; ++u) {
#pragma unroll
            for (int g = 0; g < Heads; ++g)
                score[g][u] = k[u].dot(query[g], q_sum[g]);
        }
#pragma unroll
        for (int u = 0; u < Tile; ++u) {
#pragma unroll
            for (int g = 0; g < Heads; ++g) {
                float &x = score[g][u];
                if constexpr (Heads > 1) {
                    x = q4 ? sum_eight_score(x) : sum_half_score(x);
                } else {
#pragma unroll
                    for (int d = lanes / 2; d > 0; d >>= 1)
                        x += __shfl_xor(x, d, lanes);
                }
            }
        }

#pragma unroll
        for (int g = 0; g < Heads; ++g) {
            float next = peak[g];
#pragma unroll
            for (int u = 0; u < Tile; ++u)
                next = fmaxf(next, score[g][u]);
            // With multiple heads, skip the exact scale-by-one when the max is unchanged.
            if (Heads == 1 || next > peak[g]) {
                float scale = exp2f(peak[g] - next);
                peak[g] = next;
                sum[g] *= scale;
                offset[g] *= scale;
#pragma unroll
                for (int i = 0; i < width; ++i)
                    acc[g][i] *= scale;
            }
        }
#pragma unroll
        for (int u = 0; u < Tile; ++u) {
#pragma unroll
            for (int g = 0; g < Heads; ++g) {
                float p = exp2f(score[g][u] - peak[g]);
                sum[g] += p;
                v[u].add(p, acc[g], offset[g]);
            }
        }
    };

#pragma clang loop unroll(disable)
    for (int part = 0; part < 2; ++part) {
        auto span = part ? ranges.second : ranges.first;
        int t = 0;
        // Full tiles keep the wave active. In the tail, complete subgroups participate.
        constexpr int tile = Paired && Heads == 2 ? 4 : 2;
        for (; t + tile * stride <= span.length; t += tile * stride)
            update.template operator()<tile>(span.first + t + threadIdx.x / lanes);
        for (t += threadIdx.x / lanes; t < span.length; t += stride)
            update.template operator()<1>(span.first + t);
    }

#pragma unroll
    for (int g = 0; g < Heads; ++g) {
        float max_all = peak[g];
#pragma unroll
        for (int d = 32; d >= lanes; d >>= 1)
            max_all = fmaxf(max_all, __shfl_xor(max_all, d));
        float w = peak[g] == -INFINITY ? 0.0f : exp2f(peak[g] - max_all);
        sum[g] *= w;
#pragma unroll
        for (int i = 0; i < width; ++i)
            acc[g][i] = (acc[g][i] + offset[g]) * w;
#pragma unroll
        for (int d = 32; d >= lanes; d >>= 1) {
            sum[g] += __shfl_xor(sum[g], d);
#pragma unroll
            for (int i = 0; i < width; ++i)
                acc[g][i] += __shfl_xor(acc[g][i], d);
        }
        int idx = (head_base + g) * splits + seg;
        if (threadIdx.x == 0) {
            pm[idx] = max_all * ln2;
            pl[idx] = sum[g];
        }
        if (threadIdx.x < lanes)
            __builtin_memcpy(po + idx * kHeadDim + lane * width, acc[g], sizeof(acc[g]));
    }
}

inline int q4_heads_per_wave(int splits) {
    return splits >= 64 ? 2 : 1;
}

template <typename KV>
inline void launch_wave_attention(hipStream_t stream, const float *q, const KV *k, const KV *v,
                                  float *pm, float *pl, float *po, int pos, const int32_t *device_pos,
                                  int slots, bool local, int splits) {
    constexpr bool q4 = std::is_same_v<KV, KvQ4Group>;
    // At eight SWA splits a pair underfills the MI50. Use the FP32
    // query pair from 16 splits on, keeping the original two-key tile.
    if (q4 ? q4_heads_per_wave(splits) == 2 : local && splits >= 16) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(wave_attention<KV, 2>), dim3(kNumQHeads / 2, 1, splits),
                           64, 0, stream, q, k, v, pm, pl, po, pos, device_pos, slots, local, splits);
        return;
    }
    hipLaunchKernelGGL(wave_attention<KV>, dim3(kNumQHeads, 1, splits), 64, 0, stream, q, k, v, pm, pl,
                       po, pos, device_pos, slots, local, splits);
}

// Batched verify variant of wave_attention for M <= 16 speculative tokens in the same split
// regime. Preserves the exact per-token key_ranges(pos + tok, ...) and FP32 reduction order
// of single-token wave_attention<KV, Heads, false>.
// Grid: dim3(count, kNumQHeads / Heads, splits), Block: 64.
template <typename KV, int Heads = 1>
__global__ __launch_bounds__(64, 2) void wave_attention_verify(
    const float *__restrict__ q, const KV *__restrict__ keys, const KV *__restrict__ values,
    float *__restrict__ pm, float *__restrict__ pl, float *__restrict__ po, int pos,
    int slots, bool local, int splits) {
    constexpr float log2e = 1.44269504089f, ln2 = 0.69314718056f;
    constexpr bool q4 = std::is_same_v<KV, KvQ4Group>;
    using Vector = std::conditional_t<q4, WaveQ4<Heads == 2>, WaveHalf>;
    constexpr int lanes = q4 ? 8 : 16, width = kHeadDim / lanes, stride = 64 / lanes;
    static_assert(Heads == 1 || Heads == 2);
    static_assert((kNumQHeads / kNumKVHeads) % Heads == 0);
    int tok = blockIdx.x;
    int head_base = blockIdx.y * Heads;
    int seg = blockIdx.z;
    int lane = threadIdx.x % lanes;
    int kv_head = head_base / (kNumQHeads / kNumKVHeads);
    auto ranges = key_ranges(pos + tok, slots, local, seg, splits);

    const float *q_tok = q + size_t(tok) * kNumQHeads * kHeadDim;
    float query[Heads][width];
    float q_sum[Heads] = {};
#pragma unroll
    for (int g = 0; g < Heads; ++g) {
#pragma unroll
        for (int i = 0; i < width; ++i) {
            float x = q_tok[(head_base + g) * kHeadDim + lane * width + i] *
                      (kInvSqrtHeadDim * log2e);
            query[g][i] = x;
            q_sum[g] += x;
        }
    }
    float acc[Heads][width] = {};
    float peak[Heads], sum[Heads] = {}, offset[Heads] = {};
#pragma unroll
    for (int g = 0; g < Heads; ++g)
        peak[g] = -INFINITY;

    auto update = [&]<int Tile>(int slot) {
        Vector k[Tile], v[Tile];
        float score[Heads][Tile];
#pragma unroll
        for (int u = 0; u < Tile; ++u) {
            int row = (slot + u * stride) * kNumKVHeads + kv_head;
            k[u].load(keys, row, lane);
            v[u].load(values, row, lane);
        }
#pragma unroll
        for (int u = 0; u < Tile; ++u) {
#pragma unroll
            for (int g = 0; g < Heads; ++g)
                score[g][u] = k[u].dot(query[g], q_sum[g]);
        }
#pragma unroll
        for (int u = 0; u < Tile; ++u) {
#pragma unroll
            for (int g = 0; g < Heads; ++g) {
                float &x = score[g][u];
                if constexpr (Heads > 1) {
                    x = q4 ? sum_eight_score(x) : sum_half_score(x);
                } else {
#pragma unroll
                    for (int d = lanes / 2; d > 0; d >>= 1)
                        x += __shfl_xor(x, d, lanes);
                }
            }
        }

#pragma unroll
        for (int g = 0; g < Heads; ++g) {
            float next = peak[g];
#pragma unroll
            for (int u = 0; u < Tile; ++u)
                next = fmaxf(next, score[g][u]);
            if (Heads == 1 || next > peak[g]) {
                float scale = exp2f(peak[g] - next);
                peak[g] = next;
                sum[g] *= scale;
                offset[g] *= scale;
#pragma unroll
                for (int i = 0; i < width; ++i)
                    acc[g][i] *= scale;
            }
        }
#pragma unroll
        for (int u = 0; u < Tile; ++u) {
#pragma unroll
            for (int g = 0; g < Heads; ++g) {
                float p = exp2f(score[g][u] - peak[g]);
                sum[g] += p;
                v[u].add(p, acc[g], offset[g]);
            }
        }
    };

#pragma clang loop unroll(disable)
    for (int part = 0; part < 2; ++part) {
        auto span = part ? ranges.second : ranges.first;
        int t = 0;
        for (; t + 2 * stride <= span.length; t += 2 * stride)
            update.template operator()<2>(span.first + t + threadIdx.x / lanes);
        for (t += threadIdx.x / lanes; t < span.length; t += stride)
            update.template operator()<1>(span.first + t);
    }

#pragma unroll
    for (int g = 0; g < Heads; ++g) {
        float max_all = peak[g];
#pragma unroll
        for (int d = 32; d >= lanes; d >>= 1)
            max_all = fmaxf(max_all, __shfl_xor(max_all, d));
        float w = peak[g] == -INFINITY ? 0.0f : exp2f(peak[g] - max_all);
        sum[g] *= w;
#pragma unroll
        for (int i = 0; i < width; ++i)
            acc[g][i] = (acc[g][i] + offset[g]) * w;
#pragma unroll
        for (int d = 32; d >= lanes; d >>= 1) {
            sum[g] += __shfl_xor(sum[g], d);
#pragma unroll
            for (int i = 0; i < width; ++i)
                acc[g][i] += __shfl_xor(acc[g][i], d);
        }
        size_t idx = (size_t(tok) * kNumQHeads + size_t(head_base + g)) * size_t(splits) +
                     size_t(seg);
        if (threadIdx.x == 0) {
            pm[idx] = max_all * ln2;
            pl[idx] = sum[g];
        }
        if (threadIdx.x < lanes)
            __builtin_memcpy(po + idx * kHeadDim + lane * width, acc[g], sizeof(acc[g]));
    }
}

template <typename KV>
inline void launch_wave_attention_verify(hipStream_t stream, const float *q, const KV *k,
                                         const KV *v, float *pm, float *pl, float *po, int pos,
                                         int count, int slots, bool local, int splits) {
    constexpr bool q4 = std::is_same_v<KV, KvQ4Group>;
    if (q4 ? q4_heads_per_wave(splits) == 2 : local && splits >= 16) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(wave_attention_verify<KV, 2>),
                           dim3(unsigned(count), kNumQHeads / 2, unsigned(splits)), 64, 0, stream,
                           q, k, v, pm, pl, po, pos, slots, local, splits);
        return;
    }
    hipLaunchKernelGGL(wave_attention_verify<KV>,
                       dim3(unsigned(count), kNumQHeads, unsigned(splits)), 64, 0, stream, q, k, v,
                       pm, pl, po, pos, slots, local, splits);
}
} // namespace muse
#endif
