#pragma once
#include "attention.hpp"
#include "projection.hpp"

namespace muse {
__global__ void gather(const Q4 *w, const int *ids, float *out) {
    int m = blockIdx.y, b = blockIdx.x;
    auto &v = w[ids[m] * (hidden / 256) + b];
    for (int i = threadIdx.x; i < 256; i += 64)
        out[m * hidden + b * 256 + i] = decode(v, i);
}

// In-place RMS is safe after all threads have completed the first pass.
__global__ void norm(const float *x, const float *weight, const float *skip, float *out) {
    __shared__ float wave[4];
    int l = threadIdx.x, start = blockIdx.x * hidden;
    float ss = 0;
    for (int i = l; i < hidden; i += 256) {
        float a = x[start + i];
        ss += a * a;
    }
    ss = reduce<64>(ss);
    if (l % 64 == 0)
        wave[l / 64] = ss;
    __syncthreads();
    float inv = rsqrtf(((wave[0] + wave[1]) + (wave[2] + wave[3])) / hidden + (skip ? 1e-8f : 1e-5f));
    for (int i = l; i < hidden; i += 256)
        out[start + i] =
            x[start + i] * inv * (weight ? weight[i] : 1.f) + (skip ? skip[start + i] : 0.f);
}

__global__ void rope_table(float2 *table, int pos) {
    int j = threadIdx.x;
    float freq = float(pow(500000.0, -double(j) / 64));
    float2 cs;
    sincosf(float(pos + blockIdx.x) * freq, &cs.y, &cs.x);
    table[blockIdx.x * 64 + j] = cs;
}

struct KV {
    void *data;
    int slots;
    bool q8;
    __device__ int base(int head, int t, int value) const {
        return ((value * 2 + head) * slots + t % slots) * 128;
    }
    __device__ void write(int idx, float a, int *error) const {
        if (q8)
            encode(a, static_cast<KV8 *>(data) + idx / 32, error);
        else {
            _Float16 v = _Float16(a);
            if (!isfinite(float(v)))
                atomicExch(error, 1);
            static_cast<_Float16 *>(data)[idx] = v;
        }
    }
    __device__ float read(int idx) const {
        if (!q8)
            return float(static_cast<_Float16 *>(data)[idx]);
        auto &a = static_cast<KV8 *>(data)[idx / 32];
        return float(a.dx) * a.codes[idx % 32];
    }
};

// Normalize Q and K per head. Each lane owns a pair in GGUF order.
__global__ void prepare(float *q, float *k, const float *qw, const float *kw, const float2 *table) {
    int h = blockIdx.x, m = blockIdx.y, l = threadIdx.x;
    float *x = (h < 32 ? q + (32 * m + h) * 128 : k + (2 * m + h - 32) * 128) + l * 2;
    auto *w = (h < 32 ? qw : kw) + l * 2;
    float a = x[0], b = x[1];
    float inv = rsqrtf(reduce<64>(a * a + b * b) / 128 + 1e-5f);
    a *= inv * w[0];
    b *= inv * w[1];
    if (table) {
        float2 cs = table[m * 64 + l];
        x[0] = a * cs.x - b * cs.y;
        x[1] = a * cs.y + b * cs.x;
    } else {
        x[0] = a;
        x[1] = b;
    }
}

__global__ void append(KV kv, int pos, const float *k, const float *v, int *error) {
    int h = blockIdx.x, m = blockIdx.y, i = threadIdx.x;
    int offset = kv.base(h % 2, pos + m, h / 2);
    kv.write(offset + i, (h < 2 ? k : v)[m * 256 + (h % 2) * 128 + i], error);
}

// One wave per query/head/segment. Only committed or causal slots are read.
struct Partial {
    float peak, mass, value[128];
};
__global__ void attention(const float *q, KV kv, int pos, bool local, Partial *parts, float *out) {
    int h = blockIdx.x, m = blockIdx.y, s = blockIdx.z, l = threadIdx.x;
    auto spans = key_ranges(pos + m, kv.slots, local, s, gridDim.z);
    int base = (m * 32 + h) * 128 + l;
    float q0 = q[base], q1 = q[base + 64];
    float peak = -INFINITY, mass = 0, a = 0, b = 0;
    for (int part = 0; part < 2; ++part) {
        KeySpan span = part == 0 ? spans.first : spans.second;
        int first = ((h / 16) * kv.slots + span.first) * 128 + l;
        for (int j = 0; j < span.length; ++j) {
            int idx = first + j * 128;
            float score = reduce<64>(q0 * kv.read(idx) + q1 * kv.read(idx + 64)) * 0.08838834764831845f;
            float next = fmaxf(peak, score), r = expf(peak - next), w = expf(score - next);
            idx += 2 * kv.slots * 128;
            a = r * a + w * kv.read(idx);
            b = r * b + w * kv.read(idx + 64);
            mass = r * mass + w;
            peak = next;
        }
    }
    if (gridDim.z == 1) {
        out[base] = a / mass;
        out[base + 64] = b / mass;
    } else {
        // Split is enabled only for a single query.
        auto &p = parts[h * gridDim.z + s];
        if (!l) {
            p.peak = peak;
            p.mass = mass;
        }
        p.value[l] = a;
        p.value[l + 64] = b;
    }
}

__global__ void merge(const Partial *parts, int splits, float *out) {
    int h = blockIdx.x, i = threadIdx.x;
    float peak = -INFINITY, mass = 0, acc = 0;
    for (int s = 0; s < splits; ++s) {
        auto &p = parts[h * splits + s];
        float next = fmaxf(peak, p.peak), r = expf(peak - next), w = expf(p.peak - next);
        mass = r * mass + w * p.mass;
        acc = r * acc + w * p.value[i];
        peak = next;
    }
    out[h * 128 + i] = acc / mass;
}

__global__ void gated(float *x, const float *gate, bool silu) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float g = gate[i], z = expf(-fabsf(g));
    float sigmoid = (g < 0 ? z : 1.f) / (1.f + z);
    x[i] *= silu ? g * sigmoid : sigmoid;
}

struct Candidate {
    float score;
    int id;
};
__device__ inline Candidate best(Candidate a, Candidate b) {
    return (b.score > a.score || (b.score == a.score && b.id < a.id)) ? b : a;
}

template <bool Final>
__global__ void greedy(float *logits, Candidate *groups, int *result, int *error) {
    __shared__ Candidate candidates[256];
    int l = threadIdx.x;
    Candidate winner{-INFINITY, vocab};
    if constexpr (Final) {
        for (int i = l; i < (vocab + 255) / 256; i += 256)
            winner = best(winner, groups[i]);
    } else {
        int i = blockIdx.x * 256 + l;
        if (i < vocab) {
            float v = logits[i];
            if (!isfinite(v))
                atomicExch(error, 1);
            logits[i] = 20.f * tanhf(v * (0.196116135f / 20.f));
            winner = {logits[i], i};
        }
    }
    candidates[l] = winner;
    for (int step = 128; step; step /= 2) {
        __syncthreads();
        if (l < step)
            candidates[l] = best(candidates[l], candidates[l + step]);
    }
    if (!l) {
        if constexpr (Final)
            *result = candidates[0].id;
        else
            groups[blockIdx.x] = candidates[0];
    }
}
} // namespace muse
