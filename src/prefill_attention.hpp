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
    return sum_eight_score(x);
}

constexpr int kHeadsPerKV = kNumQHeads / kNumKVHeads;

template <typename KV>
__device__ inline float read_attention_kv(const KV *p, int row, int d) {
    if constexpr (std::is_same_v<KV, __half>)
        return __half2float(p[row * kHeadDim + d]);
    else
        return kv_q4_dequant_elem(p[row * kKvQ4GroupsPerHead + d / kKvQ4GroupSize],
                                  d % kKvQ4GroupSize);
}

// Fixed schedule: parallelize scores and running maxima, never the FP32
// recurrence over keys. A decode partition holds at most 2048 keys.
template <typename KV>
constexpr int kOrderedThreads = std::is_same_v<KV, KvQ4Group> ? 256 : 512;
template <typename KV>
__global__ __launch_bounds__(kOrderedThreads<KV>) void ordered_attention(
    const float *q, const KV *keys, const KV *values, const float *gate, float *out, float *pm,
    float *pl, float *po, int pos, const int32_t *device_pos, int slots, bool local, int splits) {
    constexpr int lanes = 8, tile = kHeadDim / lanes;
    constexpr int threads = kOrderedThreads<KV>, waves = threads / 64;
    constexpr int limit = kPartitionKeys, per_lane = limit / threads;
    static_assert(limit == threads * per_lane && window <= limit);
    int head = blockIdx.x, tok = blockIdx.y, seg = blockIdx.z;
    int kv = head / kHeadsPerKV, d = threadIdx.x, lane = d % lanes;
    int idx = tok * kNumQHeads + head;
    auto span = key_span((device_pos ? *device_pos : pos) + tok, local, seg, splits);
    int start = local ? span.first % slots : span.first;
    auto row = [&](int t) {
        int key = start + t;
        return (key >= slots ? key - slots : key) * kNumKVHeads + kv;
    };
    float query[tile];
#pragma unroll
    for (int i = 0; i < tile; ++i)
        query[i] = q[idx * kHeadDim + lane + i * lanes] * kInvSqrtHeadDim;
    __shared__ float scores[limit];
    for (int t = d / lanes; t < span.length; t += blockDim.x / lanes) {
        float dot[tile];
#pragma unroll
        for (int i = 0; i < tile; ++i)
            dot[i] = query[i] * read_attention_kv(keys, row(t), lane + i * lanes);
#pragma unroll
        for (int z = tile / 2; z; z >>= 1)
#pragma unroll
            for (int i = 0; i < z; ++i)
                dot[i] += dot[i + z];
        float score = sum_eight_score(dot[0]);
        if (!lane)
            scores[t] = score;
    }
    __syncthreads();
    // Each lane owns consecutive scores. Scan inside each Wave64,
    // then fold in all earlier waves to get the previous maximum.
    __shared__ float scales[limit], maxima[waves];
    float x[per_lane], top = -INFINITY;
#pragma unroll
    for (int i = 0; i < per_lane; ++i) {
        x[i] = per_lane * d + i < span.length ? scores[per_lane * d + i] : -INFINITY;
        top = fmaxf(top, x[i]);
    }
#pragma unroll
    for (int delta = 1; delta < 64; delta *= 2) {
        float prev = __shfl_up(top, delta);
        if (d % 64 >= delta)
            top = fmaxf(top, prev);
    }
    if (d % 64 == 63)
        maxima[d / 64] = top;
    __syncthreads();
    float peak = __shfl_up(top, 1);
    if (d % 64 == 0)
        peak = -INFINITY;
#pragma unroll
    for (int i = 0; i < waves; ++i)
        if (i < d / 64)
            peak = fmaxf(peak, maxima[i]);
#pragma unroll
    for (int i = 0; i < per_lane; ++i) {
        float next = fmaxf(peak, x[i]);
        float weight = expf(-fabsf(peak - x[i]));
        scales[per_lane * d + i] = x[i] > peak ? weight : 1;
        scores[per_lane * d + i] = x[i] > peak ? 1 : weight;
        peak = next;
    }
    __syncthreads();
    // Stage four adjacent Q4 values per lane from a single word. Keep
    // FP16 scalar loads. Only the first two waves update the recurrence.
    constexpr bool q4 = std::is_same_v<KV, KvQ4Group>;
    constexpr int size = q4 ? 8 : 64, pack = q4 ? 4 : 1;
    constexpr int cols = kHeadDim / pack, rows = threads / cols;
    static_assert(size % rows == 0);
    __shared__ float vs[size][kHeadDim];
    float sum = 0, acc = 0;
    int t = 0;
    for (; t + size <= span.length; t += size) {
        float batch[size / rows][pack];
        int col = d % cols * pack;
#pragma unroll
        for (int j = 0; j < size / rows; ++j)
#pragma unroll
            for (int i = 0; i < pack; ++i)
                batch[j][i] = read_attention_kv(values, row(t + rows * j + d / cols), col + i);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < size / rows; ++j)
#pragma unroll
            for (int i = 0; i < pack; ++i)
                vs[rows * j + d / cols][col + i] = batch[j][i];
        __syncthreads();
        if (d < kHeadDim) {
#pragma unroll
            for (int i = 0; i < size; ++i) {
                sum = sum * scales[t + i] + scores[t + i];
                acc = acc * scales[t + i] + scores[t + i] * vs[i][d];
            }
        }
    }
    if (d >= kHeadDim)
        return;
    peak = -INFINITY;
#pragma unroll
    for (int i = 0; i < waves; ++i)
        peak = fmaxf(peak, maxima[i]);
    for (; t < span.length; ++t) {
        float scale = scales[t], p = scores[t];
        sum = sum * scale + p;
        acc = acc * scale + p * read_attention_kv(values, row(t), d);
    }
    if (splits == 1) {
        float a = acc * (sum > 0 ? 1.0f / sum : 0);
        if (gate)
            a *= 1.0f / (1.0f + expf(-gate[tok * kQkvgCols + 4608 + head * kHeadDim + d]));
        out[idx * kHeadDim + d] = a;
    } else {
        int o = idx * splits + seg;
        if (!d) {
            pm[o] = peak;
            pl[o] = sum;
        }
        po[o * kHeadDim + d] = acc;
    }
}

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
    for (int off = 0; off < length; off += tile) {
        int count = min(tile, length - off);
        // Adjacent Q4 components share one packed word and both metadata
        // fields. Decode pairs only for the two-query Global Q4 grid.
        constexpr int pack = TileQ == 2 && std::is_same_v<KV, KvQ4Group> ? 2 : 1;
        constexpr int cols = kHeadDim / pack;
        for (int i = threadIdx.x; i < count * cols; i += kHeadsPerKV * Lanes * TileQ) {
            int t = i / cols, d = i % cols * pack;
            int key = base + off + t;
            int row = (key >= slots ? key - slots : key) * kNumKVHeads + kv_head;
#pragma unroll
            for (int j = 0; j < pack; ++j) {
                keys[t][slot(d + j)] = read_attention_kv(k_cache, row, d + j);
                values[t][slot(d + j)] = read_attention_kv(v_cache, row, d + j);
            }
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
    // Long Q4 prefixes supply enough independent partitions for paired
    // queries even at the native CLI chunk size of 128.
    bool deep_q4 = std::is_same_v<KV, KvQ4Group> && m >= 128 && splits >= 16;
    int tile = (m >= 512 || deep_q4) ? 2 : 1;
    auto kernel = tile == 2 ? prefill_attention<KV, 8, 2>
                            : (small ? prefill_attention<KV, 16> : prefill_attention<KV, 8>);
    hipLaunchKernelGGL(kernel, dim3(kNumKVHeads, (m + tile - 1) / tile, splits),
                       kHeadsPerKV * (small ? 16 : 8) * tile, 0, stream,
                       q, k, v, gate, out, pm, pl, po, pos, slots, local, splits, m);
}
} // namespace muse
#endif
