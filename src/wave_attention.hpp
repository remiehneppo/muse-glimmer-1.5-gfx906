#pragma once
#include "kv_q4_kernels.hpp"
#include <type_traits>

#ifdef __HIPCC__
namespace muse {

// A subgroup reads a whole key. Each FP16 lane owns 8 components, each
// Q4 lane owns half of one 32-component group. For Q4, factor the common
// scale and offset out of the dot product and the weighted V accumulation.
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

    __device__ void add(float p, float *acc, float &) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __half22float2(h[i]);
            acc[2 * i] = fmaf(p, f.x, acc[2 * i]);
            acc[2 * i + 1] = fmaf(p, f.y, acc[2 * i + 1]);
        }
    }
};

struct WaveQ4 {
    uint32_t codes[2];
    __half2 meta;

    __device__ void load(const KvQ4Group *cache, int row, int lane) {
        const auto &g = cache[row * kKvQ4GroupsPerHead + lane / 2];
        __builtin_memcpy(codes, g.codes + (lane % 2) * 2, sizeof(codes));
        __builtin_memcpy(&meta, reinterpret_cast<const char *>(&g) + offsetof(KvQ4Group, scale_bits),
                         sizeof(meta));
    }

    __device__ float code(int i) const { return float((codes[i / 8] >> (4 * (i % 8))) & 15u); }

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

// One Wave64 processes one partition. With enough partitions, two adjacent
// Q heads share their K/V loads and unpacking. The pair needs more registers
// per lane. A two-wave minimum lets both Q4 variants avoid scratch spills.
template <typename KV, int Heads = 1>
__global__ __launch_bounds__(64, 2) void wave_attention(
    const float *__restrict__ q, const KV *__restrict__ keys, const KV *__restrict__ values,
    float *__restrict__ pm, float *__restrict__ pl, float *__restrict__ po, int pos,
    const int32_t *device_pos, int slots, bool local, int splits) {
    constexpr float log2e = 1.44269504089f, ln2 = 0.69314718056f;
    constexpr bool q4 = std::is_same_v<KV, KvQ4Group>;
    using Vector = std::conditional_t<q4, WaveQ4, WaveHalf>;
    constexpr int lanes = q4 ? 8 : 16, width = kHeadDim / lanes, stride = 64 / lanes;
    static_assert(Heads == 1 || (q4 && Heads == 2));
    static_assert((kNumQHeads / kNumKVHeads) % Heads == 0);
    int head_base = blockIdx.x * Heads, seg = blockIdx.z, lane = threadIdx.x % lanes;
    int kv_head = head_base / (kNumQHeads / kNumKVHeads);
    auto ranges = key_ranges(device_pos ? *device_pos : pos, slots, local, seg, splits);

    float query[Heads][width], q_sum[Heads] = {};
#pragma unroll
    for (int g = 0; g < Heads; ++g) {
#pragma unroll
        for (int i = 0; i < width; ++i) {
            query[g][i] = q[(head_base + g) * kHeadDim + lane * width + i] * (kInvSqrtHeadDim * log2e);
            q_sum[g] += query[g][i];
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
        for (int d = lanes / 2; d > 0; d >>= 1)
#pragma unroll
            for (int u = 0; u < Tile; ++u)
#pragma unroll
                for (int g = 0; g < Heads; ++g)
                    score[g][u] += __shfl_xor(score[g][u], d, lanes);

#pragma unroll
        for (int g = 0; g < Heads; ++g) {
            float next = peak[g];
#pragma unroll
            for (int u = 0; u < Tile; ++u)
                next = fmaxf(next, score[g][u]);
            // With two heads, skip the exact scale-by-one when the max is unchanged.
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
    if constexpr (std::is_same_v<KV, KvQ4Group>) {
        if (q4_heads_per_wave(splits) == 2) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(wave_attention<KV, 2>), dim3(kNumQHeads / 2, 1, splits),
                               64, 0, stream, q, k, v, pm, pl, po, pos, device_pos, slots, local,
                               splits);
            return;
        }
    }
    hipLaunchKernelGGL(wave_attention<KV>, dim3(kNumQHeads, 1, splits), 64, 0, stream, q, k, v, pm, pl,
                       po, pos, device_pos, slots, local, splits);
}
} // namespace muse
#endif
