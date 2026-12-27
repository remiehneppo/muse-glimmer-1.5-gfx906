#pragma once
#include "kv_q4_kernels.hpp"
#include <type_traits>

#ifdef __HIPCC__
namespace muse {

// Reduce neighboring lanes in the same order as the low stages of the
// Wave64 tree. Each subgroup (8 or 16 lanes) owns one query head.
template <int Lanes> __device__ __forceinline__ float prefill_score(float x) {
    static_assert(Lanes == 8 || Lanes == 16);
    if constexpr (Lanes == 16)
        x += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), (8 << 10) | 31));
    x += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), (4 << 10) | 31));
    // Quad permutations for XOR 2 and XOR 1.
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x4e, 15, 15, 0));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0xb1, 15, 15, 0));
    return x;
}

constexpr int kHeadsPerKV = kNumQHeads / kNumKVHeads;

// One block per (KV head, query token, partition). Dequantize a tile
// once for all 16 query heads. Keep the original online softmax order.
template <typename KV, int Lanes>
__global__ __launch_bounds__(kHeadsPerKV *Lanes) void prefill_attention(
    const float *__restrict__ q, const KV *__restrict__ k_cache, const KV *__restrict__ v_cache,
    const float *__restrict__ gate, float *__restrict__ out, float *__restrict__ pm,
    float *__restrict__ pl, float *__restrict__ po, int pos, int slots, bool local, int splits) {
    constexpr int width = kHeadDim / Lanes, tile = 8;
    constexpr int unroll = Lanes == 16 ? 2 : 1;
    int kv_head = blockIdx.x, tok = blockIdx.y, seg = blockIdx.z;
    int head = kv_head * kHeadsPerKV + threadIdx.x / Lanes;
    int lane = threadIdx.x % Lanes;
    int idx = tok * kNumQHeads + head;
    auto ranges = key_ranges(pos + tok, slots, local, seg, splits);
    float query[width], acc[width] = {}, peak = -INFINITY, sum = 0;
#pragma unroll
    for (int i = 0; i < width; ++i)
        query[i] = q[idx * kHeadDim + lane + i * Lanes] * kInvSqrtHeadDim;

    __shared__ float keys[tile][kHeadDim], values[tile][kHeadDim];
    // For eight lanes, put each pair of consecutive per-lane components
    // next to one another in LDS. This permits 64-bit reads without changing
    // the physical KV layout or the order of the score reduction.
    auto slot = [](int d) {
        if constexpr (Lanes == 8)
            return (d / 16) * 16 + (d % 8) * 2 + (d / 8) % 2;
        return d;
    };
    auto load = [](const KV *p, int row, int d) {
        if constexpr (std::is_same_v<KV, __half>)
            return __half2float(p[row * kHeadDim + d]);
        else
            return kv_q4_dequant_elem(p[row * kKvQ4GroupsPerHead + d / kKvQ4GroupSize],
                                      d % kKvQ4GroupSize);
    };
#pragma clang loop unroll(disable)
    for (int part = 0; part < 2; ++part) {
        auto span = part ? ranges.second : ranges.first;
        for (int off = 0; off < span.length; off += tile) {
            int count = min(tile, span.length - off);
            for (int i = threadIdx.x; i < count * kHeadDim; i += kHeadsPerKV * Lanes) {
                int t = i / kHeadDim, d = i % kHeadDim;
                int row = (span.first + off + t) * kNumKVHeads + kv_head;
                keys[t][slot(d)] = load(k_cache, row, d);
                values[t][slot(d)] = load(v_cache, row, d);
            }
            __syncthreads();
#pragma clang loop unroll_count(unroll)
            for (int t = 0; t < count; ++t) {
                float dot[width];
#pragma unroll
                for (int i = 0; i < width; ++i)
                    dot[i] = query[i] * keys[t][slot(i * Lanes + lane)];
                // First combine dimensions 64 apart, then 32, etc. The
                // remaining stages cross lanes within the subgroup.
#pragma unroll
                for (int z = width / 2; z; z >>= 1)
#pragma unroll
                    for (int i = 0; i < z; ++i)
                        dot[i] += dot[i + z];
                float score = prefill_score<Lanes>(dot[0]);
                // One of the two softmax factors is exactly one. Rescale
                // the accumulated state only when the running max changes.
                float p = expf(-fabsf(score - peak));
                if (score > peak) {
                    peak = score;
                    sum *= p;
#pragma unroll
                    for (int i = 0; i < width; ++i)
                        acc[i] *= p;
                    p = 1.0f;
                }
                sum += p;
#pragma unroll
                for (int i = 0; i < width; ++i)
                    acc[i] += p * values[t][slot(i * Lanes + lane)];
            }
            __syncthreads();
        }
    }

    if (splits == 1) {
        float inv = sum > 0 ? 1.0f / sum : 0;
#pragma unroll
        for (int i = 0; i < width; ++i) {
            int d = lane + i * Lanes;
            float a = acc[i] * inv;
            if (gate)
                a *= 1.0f / (1.0f + expf(-gate[tok * kQkvgCols + 4608 + head * kHeadDim + d]));
            out[idx * kHeadDim + d] = a;
        }
    } else {
        int o = idx * splits + seg;
        if (!lane) {
            pm[o] = peak;
            pl[o] = sum;
        }
#pragma unroll
        for (int i = 0; i < width; ++i)
            po[o * kHeadDim + lane + i * Lanes] = acc[i];
    }
}

template <typename KV>
inline void launch_prefill_attention(hipStream_t stream, const float *q, const KV *k, const KV *v,
                                     const float *gate, float *out, float *pm, float *pl, float *po,
                                     int pos, int m, int slots, bool local, int splits) {
    // More lanes per head hide latency when there are few query blocks.
    bool small = m * splits < 96;
    auto kernel = small ? prefill_attention<KV, 16> : prefill_attention<KV, 8>;
    hipLaunchKernelGGL(kernel, dim3(kNumKVHeads, m, splits), kHeadsPerKV * (small ? 16 : 8), 0, stream,
                       q, k, v, gate, out, pm, pl, po, pos, slots, local, splits);
}
} // namespace muse
#endif
