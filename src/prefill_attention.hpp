#pragma once
#include "wave_attention.hpp"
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

// One block per (KV head, query tile, partition). Dequantize a tile
// once for all 16 query heads. Keep the original online softmax order.
template <typename KV, int Lanes, int TileQ = 1, bool Paired = false>
__global__ __launch_bounds__(kHeadsPerKV * Lanes * TileQ) void prefill_attention(
    const float *__restrict__ q, const KV *__restrict__ k_cache, const KV *__restrict__ v_cache,
    const float *__restrict__ gate, float *__restrict__ out, float *__restrict__ pm,
    float *__restrict__ pl, float *__restrict__ po, int pos, int slots, bool local, int splits, int m) {
    constexpr int width = kHeadDim / Lanes, tile = 8;
    constexpr int unroll = Lanes == 16 ? 2 : 1;
    int kv_head = blockIdx.x, first = blockIdx.y * TileQ, seg = blockIdx.z;
    // Every Wave64 belongs to a single query. Keep its bounds in scalar registers.
    static_assert((Lanes * kHeadsPerKV) % 64 == 0);
    int tok = first + __builtin_amdgcn_readfirstlane(threadIdx.x / (Lanes * kHeadsPerKV));
    int head = kv_head * kHeadsPerKV + threadIdx.x / Lanes % kHeadsPerKV;
    int lane = threadIdx.x % Lanes;
    // Padded waves must participate in both barriers. Clamp reads and suppress writes.
    int last = min(first + TileQ - 1, m - 1);
    int idx = min(tok, last) * kNumQHeads + head;
    auto visible = key_span(pos + min(tok, last), local, seg, splits);
    // Both partition endpoints advance monotonically, including at the SWA boundary.
    int begin = key_span(pos + first, local, seg, splits).first;
    auto tail = key_span(pos + last, local, seg, splits);
    int length = tail.first + tail.length - begin;
    int base = local ? begin % slots : begin;
    // Paired is benchmark-only. Rounding dequantized Global Q4 again is not valid.
    static_assert(!Paired || (Lanes == 8 && std::is_same_v<KV, __half>));
    using Query = std::conditional_t<Paired, WaveQueryPair, float>;
    Query query[Paired ? width / 2 : width];
    float acc[width] = {}, peak = -INFINITY, sum = 0;
#pragma unroll
    for (int i = 0; i < width; ++i) {
        float x = q[idx * kHeadDim + lane + i * Lanes] * kInvSqrtHeadDim;
        if constexpr (Paired)
            query[i / 2].set(i % 2, x);
        else
            query[i] = x;
    }

    using Component = std::conditional_t<Paired, _Float16, float>;
    __shared__ Component keys[tile][kHeadDim], values[tile][kHeadDim];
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
    for (int off = 0; off < length; off += tile) {
        int count = min(tile, length - off);
        for (int i = threadIdx.x; i < count * kHeadDim; i += kHeadsPerKV * Lanes * TileQ) {
            int t = i / kHeadDim, d = i % kHeadDim;
            int key = base + off + t;
            int row = (key >= slots ? key - slots : key) * kNumKVHeads + kv_head;
            keys[t][slot(d)] = load(k_cache, row, d);
            values[t][slot(d)] = load(v_cache, row, d);
        }
        __syncthreads();
        int lo = TileQ == 1 ? 0 : visible.first - begin - off;
        int hi = TileQ == 1 ? count : min(count, lo + visible.length);
#pragma clang loop unroll_count(unroll)
        for (int t = max(0, lo); t < hi; ++t) {
            float partial = 0;
            if constexpr (Paired) {
#pragma unroll
                for (int i = 0; i < width / 2; ++i) {
                    WaveHalf2 k;
                    __builtin_memcpy(&k, &keys[t][slot(2 * i * Lanes + lane)], sizeof(k));
                    partial = query[i].dot(k, partial);
                }
            } else {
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
                partial = dot[0];
            }
            float score = prefill_score<Lanes>(partial);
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
                acc[i] += p * float(values[t][slot(i * Lanes + lane)]);
        }
        __syncthreads();
    }
    if (tok >= m)
        return;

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
    int tile = m >= 512 ? 2 : 1;
    auto kernel = tile == 2 ? prefill_attention<KV, 8, 2>
                            : (small ? prefill_attention<KV, 16> : prefill_attention<KV, 8>);
    hipLaunchKernelGGL(kernel, dim3(kNumKVHeads, (m + tile - 1) / tile, splits),
                       kHeadsPerKV * (small ? 16 : 8) * tile, 0, stream,
                       q, k, v, gate, out, pm, pl, po, pos, slots, local, splits, m);
}
} // namespace muse
#endif
