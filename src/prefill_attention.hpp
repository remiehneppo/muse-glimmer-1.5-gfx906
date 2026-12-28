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

__device__ __forceinline__ float fast_exp2f(float x) {
    float r;
    asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

__device__ __forceinline__ float dpp_sum_8(float x) {
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0xB1, 0xf, 0xf, true));  // quad_perm:[1,0,3,2]
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x4E, 0xf, 0xf, true));  // quad_perm:[2,3,0,1]
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x141, 0xf, 0xf, true)); // row_half_mirror
    return x;
}

__device__ __forceinline__ float2 q4_scale_bias(const KvQ4Group &g) {
    __half2 meta;
    __builtin_memcpy(&meta, reinterpret_cast<const char *>(&g) + offsetof(KvQ4Group, scale_bits),
                     sizeof(meta));
    float2 so = __half22float2(meta);
    return make_float2(so.x, so.x * so.y);
}

// Zero-spill, 16-wave/CU FlashAttention-2 prefill kernel (opt-in under --adaptive-split-k).
// TileQ=4 (512 threads, <=64 VGPR on gfx906), SubK=2 matching WaveHalf2,
// hardware v_exp_f32, zero-LDS DPP reductions, unmasked fast-path, and low-VGPR loaders.
// Default `prefill_attention` stays untouched for bit-exact fixed-schedule traces.
template <typename KV, int TileK = 32, int BlockThreads = 512,
          int PairUnroll = (std::is_same_v<KV, KvQ4Group> && TileK == 64 ? 8 : 1)>
__global__ __launch_bounds__(BlockThreads, 1024 / BlockThreads) void prefill_attention_fa2_s(
    const float *__restrict__ q, const KV *__restrict__ k_cache, const KV *__restrict__ v_cache,
    const float *__restrict__ gate, float *__restrict__ out, float *__restrict__ pm,
    float *__restrict__ pl, float *__restrict__ po, int pos, int slots, bool local, int splits,
    int m) {
    constexpr int Lanes = 8;
    constexpr int TileQ = BlockThreads / (kHeadsPerKV * Lanes);
    constexpr int width = kHeadDim / Lanes; // 16
    constexpr float log2e = 1.44269504089f;
    constexpr float ln2 = 0.69314718056f;
    static_assert(TileQ == 2 || TileQ == 4);
    static_assert(BlockThreads == kHeadsPerKV * Lanes * TileQ);
    static_assert(TileK == 8 || TileK == 16 || TileK == 32 || TileK == 64);

    auto slot_pair = [](int p, int l) { return (p / 2) * 16 + l * 2 + (p % 2); };
    auto slot_v = [](int d) { return (d / 16) * 16 + (d % 8) * 2 + (d / 8) % 2; };

    int first = blockIdx.y * TileQ;
    int seg = blockIdx.z;
    int kv_head = blockIdx.x;
    int lane = threadIdx.x & (Lanes - 1);
    int last = min(first + TileQ - 1, m - 1);
    int begin = key_span(pos + first, local, seg, splits).first;
    int length = 0;
    {
        auto tail = key_span(pos + last, local, seg, splits);
        length = tail.first + tail.length - begin;
    }
    int vis_lo = 0, vis_hi = 0;
    WaveHalf2 qh[width / 2];
    {
        int tok = first + __builtin_amdgcn_readfirstlane(threadIdx.x / (Lanes * kHeadsPerKV));
        int head = kv_head * kHeadsPerKV + (threadIdx.x / Lanes) % kHeadsPerKV;
        int tok_clamped = min(tok, last);
        int idx = tok_clamped * kNumQHeads + head;
        auto visible = key_span(pos + tok_clamped, local, seg, splits);
        vis_lo = visible.first - begin;
        vis_hi = vis_lo + visible.length;
        const float *qp = q + idx * kHeadDim;
#pragma unroll
        for (int p = 0; p < width / 2; ++p) {
            float q0 = qp[16 * p + lane] * (kInvSqrtHeadDim * log2e);
            float q1 = qp[16 * p + lane + 8] * (kInvSqrtHeadDim * log2e);
            qh[p] = WaveHalf2{_Float16(q0), _Float16(q1)};
        }
    }
    int base = local ? begin % slots : begin;

    float acc[width] = {};
    float peak = -INFINITY;
    float sum = 0.0f;

    __shared__ WaveHalf2 k_lds[TileK][64];
    __shared__ WaveHalf2 v_lds[TileK / 2][128];

    auto load_tile = [&](int off, int count) {
        int tid = threadIdx.x;
        if constexpr (std::is_same_v<KV, KvQ4Group>)
            asm volatile("" : "+v"(tid));
        auto kv_row = [&](int t) {
            int key = base + off + t;
            return (key >= slots ? key - slots : key) * kNumKVHeads + kv_head;
        };
        if constexpr (std::is_same_v<KV, KvQ4Group>) {
            // Fast 32-bit WaveHalf2 LDS writes (ds_write_b32), low live VGPRs -> 0 spill.
            constexpr int k_items = TileK * 16;
            for (int idx = tid; idx < k_items; idx += BlockThreads) {
                int t = idx >> 4;
                if (t < count) {
                    int rem = idx & 15;
                    int g = rem >> 2;
                    int h = (rem >> 1) & 1;
                    int sub = rem & 1;
                    int p = g * 2 + h;
                    const auto &grp = k_cache[kv_row(t) * kKvQ4GroupsPerHead + g];
                    float2 sb = q4_scale_bias(grp);
                    uint32_t w0 = grp.codes[2 * h];
                    uint32_t w1 = grp.codes[2 * h + 1];
                    int l_base = sub * 4;
#pragma unroll 1
                    for (int j = 0; j < 4; ++j) {
                        int sh = (l_base + j) * 4;
                        float k0 = fmaf(float((w0 >> sh) & 15u), sb.x, sb.y);
                        float k1 = fmaf(float((w1 >> sh) & 15u), sb.x, sb.y);
                        k_lds[t][slot_pair(p, l_base + j)] = WaveHalf2{_Float16(k0), _Float16(k1)};
                    }
                }
            }
            constexpr int v_items = TileK * 16;
            for (int vi = tid; vi < v_items; vi += BlockThreads) {
                int kp = vi >> 5;
                int g = (vi >> 3) & 3;
                int w = (vi >> 1) & 3;
                int sub = vi & 1;
                int t0 = kp * 2;
                int d_base = g * 32 + w * 8 + sub * 4;
                if (t0 < count) {
                    const auto &grp0 = v_cache[kv_row(t0) * kKvQ4GroupsPerHead + g];
                    float2 sb0 = q4_scale_bias(grp0);
                    uint32_t w0 = grp0.codes[w];
                    float2 sb1 = make_float2(0.0f, 0.0f);
                    uint32_t w1 = 0u;
                    if (t0 + 1 < count) {
                        const auto &grp1 = v_cache[kv_row(t0 + 1) * kKvQ4GroupsPerHead + g];
                        sb1 = q4_scale_bias(grp1);
                        w1 = grp1.codes[w];
                    }
#pragma unroll 1
                    for (int j = 0; j < 4; ++j) {
                        int sh = (sub * 4 + j) * 4;
                        float v0 = fmaf(float((w0 >> sh) & 15u), sb0.x, sb0.y);
                        float v1 = fmaf(float((w1 >> sh) & 15u), sb1.x, sb1.y);
                        v_lds[kp][slot_v(d_base + j)] = WaveHalf2{_Float16(v0), _Float16(v1)};
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        v_lds[kp][slot_v(d_base + j)] = WaveHalf2{_Float16(0), _Float16(0)};
                }
            }
        } else {
            const auto *kf = reinterpret_cast<const _Float16 *>(k_cache);
            const auto *vf = reinterpret_cast<const _Float16 *>(v_cache);
            constexpr int k_pairs = TileK * 64;
            for (int i = tid; i < k_pairs; i += BlockThreads) {
                int t = i >> 6;
                if (t < count) {
                    int rem = i & 63;
                    int p = rem >> 3;
                    int l = rem & 7;
                    int d0 = 16 * p + l;
                    int row = kv_row(t) * kHeadDim;
                    k_lds[t][slot_pair(p, l)] = WaveHalf2{kf[row + d0], kf[row + d0 + 8]};
                }
            }
            constexpr int v_pairs = (TileK / 2) * 128;
            for (int i = tid; i < v_pairs; i += BlockThreads) {
                int kp = i >> 7;
                int d = i & 127;
                int t0 = kp * 2;
                _Float16 v0 = (t0 < count) ? vf[kv_row(t0) * kHeadDim + d] : _Float16(0);
                _Float16 v1 = (t0 + 1 < count) ? vf[kv_row(t0 + 1) * kHeadDim + d] : _Float16(0);
                v_lds[kp][slot_v(d)] = WaveHalf2{v0, v1};
            }
        }
    };

    auto dot_key = [&](int t) {
        float d = 0.0f;
#pragma unroll
        for (int p = 0; p < width / 2; ++p)
            d = __builtin_amdgcn_fdot2(qh[p], k_lds[t][slot_pair(p, lane)], d, false);
        return dpp_sum_8(d);
    };

    for (int off = 0; off < length; off += TileK) {
        int count = min(TileK, length - off);
        load_tile(off, count);
        __syncthreads();
        int lo = vis_lo - off;
        int hi = min(count, vis_hi - off);
        if (lo <= 0 && hi >= TileK) {
            // Amortize LDS address updates and loop control over eight pairs.
            // Keep the original two-key peak/rescale order and the short verify loop.
#pragma unroll PairUnroll
            for (int sb = 0; sb < TileK; sb += 2) {
                float s0 = dot_key(sb);
                float s1 = dot_key(sb + 1);
                float next_peak = fmaxf(peak, fmaxf(s0, s1));
                if (next_peak > peak) {
                    float scale = (peak == -INFINITY) ? 0.0f : fast_exp2f(peak - next_peak);
                    peak = next_peak;
                    sum *= scale;
#pragma unroll
                    for (int i = 0; i < width; ++i)
                        acc[i] *= scale;
                }
                float p0 = fast_exp2f(s0 - peak);
                float p1 = fast_exp2f(s1 - peak);
                sum += p0 + p1;
                WaveHalf2 pp{_Float16(p0), _Float16(p1)};
#pragma unroll
                for (int i = 0; i < width; ++i)
                    acc[i] = __builtin_amdgcn_fdot2(pp, v_lds[sb >> 1][slot_v(i * Lanes + lane)],
                                                    acc[i], false);
            }
        } else {
            for (int sb = 0; sb < TileK; sb += 2) {
                int l0 = lo - sb;
                int h0 = hi - sb;
                if (l0 >= 2 || h0 <= 0)
                    continue;
                float s0 = (0 >= l0 && 0 < h0) ? dot_key(sb) : -INFINITY;
                float s1 = (1 >= l0 && 1 < h0) ? dot_key(sb + 1) : -INFINITY;
                float tmax = fmaxf(s0, s1);
                if (tmax > -INFINITY) {
                    float next_peak = fmaxf(peak, tmax);
                    if (next_peak > peak) {
                        float scale = (peak == -INFINITY) ? 0.0f : fast_exp2f(peak - next_peak);
                        peak = next_peak;
                        sum *= scale;
#pragma unroll
                        for (int i = 0; i < width; ++i)
                            acc[i] *= scale;
                    }
                    float p0 = (s0 == -INFINITY) ? 0.0f : fast_exp2f(s0 - peak);
                    float p1 = (s1 == -INFINITY) ? 0.0f : fast_exp2f(s1 - peak);
                    sum += p0 + p1;
                    WaveHalf2 pp{_Float16(p0), _Float16(p1)};
#pragma unroll
                    for (int i = 0; i < width; ++i)
                        acc[i] = __builtin_amdgcn_fdot2(
                            pp, v_lds[sb >> 1][slot_v(i * Lanes + lane)], acc[i], false);
                }
            }
        }
        __syncthreads();
    }

    int tok = first + __builtin_amdgcn_readfirstlane(threadIdx.x / (Lanes * kHeadsPerKV));
    if (tok >= m)
        return;
    int head = kv_head * kHeadsPerKV + (threadIdx.x / Lanes) % kHeadsPerKV;
    int idx = tok * kNumQHeads + head;

    if (splits == 1) {
        float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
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
            pm[o] = (peak == -INFINITY) ? -INFINITY : peak * ln2;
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
                                     int pos, int m, int slots, bool local, int splits,
                                     bool fast_fa2 = false) {
    constexpr int kMinFa2M = std::is_same_v<KV, KvQ4Group> ? 4 : 16;
    if (fast_fa2 && m >= kMinFa2M) {
        if (m >= 128) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(prefill_attention_fa2_s<KV, 64, 512>),
                               dim3(kNumKVHeads, (m + 3) / 4, splits), 512, 0, stream,
                               q, k, v, gate, out, pm, pl, po, pos, slots, local, splits, m);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(prefill_attention_fa2_s<KV, 32, 512>),
                               dim3(kNumKVHeads, (m + 3) / 4, splits), 512, 0, stream,
                               q, k, v, gate, out, pm, pl, po, pos, slots, local, splits, m);
        }
        return;
    }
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
