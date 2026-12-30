#include "bench_stats.hpp"
#include "hip_bench.hpp"
#include "prefill_attention.hpp"
#include "sparse_attention.hpp"
#include "wave_attention.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {
using namespace muse;

#ifndef MUSE_INV_SHIFT
#define MUSE_INV_SHIFT kInvShiftDefault
#endif
constexpr int kBenchShift = MUSE_INV_SHIFT;
constexpr unsigned kWarmup = 6;
constexpr unsigned kRepeats = 40;

uint32_t next_u32(uint32_t &s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

float rand_f32(uint32_t &s) {
    return (float(next_u32(s) & 0xffffu) / 32768.0f - 1.0f) * 2.0f;
}

void check_long_reduce() {
    constexpr int states = kNumQHeads * 512, cols = kNumQHeads * kHeadDim;
    std::vector<float> data(states * (2 + kHeadDim) + kQkvgCols);
    uint32_t seed = 42;
    for (float &x : data)
        x = rand_f32(seed);
    for (int i = 0; i < states; ++i) {
        data[states + i] = std::abs(data[states + i]);
        if (i % 17 == 0) {
            data[i] = -INFINITY;
            data[states + i] = 0;
        }
    }
    Buffer buf;
    buf.allocate((data.size() + 2 * cols) * sizeof(float));
    HIP(hipMemcpy(buf.ptr, data.data(), data.size() * sizeof(float), hipMemcpyHostToDevice));
    float *pm = buf.as<float>(), *pl = pm + states, *po = pl + states;
    float *gate = po + states * kHeadDim, *out = gate + kQkvgCols;
    std::vector<float> result(2 * cols);
    for (int splits : {256, 512}) {
        for (bool gated : {false, true}) {
            hipLaunchKernelGGL(attention_splitk_reduce, kNumQHeads, kHeadDim, 0, 0,
                               pm, pl, po, gated ? gate : nullptr, out, 1, splits);
            hipLaunchKernelGGL(attention_splitk_reduce_long, kNumQHeads, kHeadDim, 0, 0,
                               pm, pl, po, gated ? gate : nullptr, out + cols, 1, splits);
            HIP(hipGetLastError());
            HIP(hipMemcpy(result.data(), out, result.size() * sizeof(float), hipMemcpyDeviceToHost));
            if (std::memcmp(result.data(), result.data() + cols, cols * sizeof(float)))
                throw std::runtime_error("long Split-K reduction differs from serial reference");
        }
    }
}

// Check both subgroup widths against the original Wave64 per head. Compare
// all partials directly so a scaling error cannot cancel during reduction.
template <class KV> void check_prefill(int pos, int m, int splits, bool local) {
    Stream st;
    auto stream = st.handle;
    int slots = local ? window + m : pos + m;
    int count = m * kNumQHeads * splits;
    uint32_t seed = 906;
    auto input = [&](int n) {
        std::vector<float> x(n);
        for (float &v : x)
            v = rand_f32(seed);
        return x;
    };
    auto cache = [&](bool keys) {
        auto x = input(slots * kNumKVHeads * kHeadDim);
        // Exercise ties, repeated rescaling across tiles and underflow on
        // the first KV head. Leave the other KV head randomized.
        if (keys && pos == 0) {
            for (int t = 0; t < m; ++t) {
                float level = t % 4 == 3 ? -16.0f : float(t / 4);
                std::fill_n(x.begin() + t * kNumKVHeads * kHeadDim, kHeadDim, level);
            }
        }
        if constexpr (std::is_same_v<KV, __half>) {
            std::vector<__half> h(x.size());
            std::transform(x.begin(), x.end(), h.begin(), [](float a) { return __float2half(a); });
            return h;
        } else {
            std::vector<KvQ4Group> h(x.size() / kKvQ4GroupSize);
            for (size_t i = 0; i < h.size(); ++i)
                kv_q4_quantize_group(x.data() + i * kKvQ4GroupSize, h[i]);
            return h;
        }
    };
    auto queries = input(m * kNumQHeads * kHeadDim), gates = input(m * kQkvgCols);
    if (pos == 0) {
        for (int t = 0; t < m; ++t)
            std::fill_n(queries.begin() + t * kNumQHeads * kHeadDim, kHeadDim, 1.0f);
    }
    auto keys = cache(true), values = cache(false);
    Buffer q, g, k, v, states;
    upload(q, queries, stream);
    upload(g, gates, stream);
    upload(k, keys, stream);
    upload(v, values, stream);
    size_t bytes = size_t(count) * (kHeadDim + 2) * sizeof(float);
    states.allocate(bytes);
    constexpr int ordered_mode = -2, reference_mode = -1, runtime_mode = 0;
    auto run = [&](int tile, bool paired = false) {
        if (paired && (!std::is_same_v<KV, __half> || (tile != 4 && tile != 8)))
            throw std::invalid_argument("paired prefill requires FP16 and TileQ 4 or 8");
        float *pm = states.as<float>(), *pl = pm + count, *po = pl + count;
        // With one partition, the gated output replaces the unused partials.
        float *out = splits == 1 ? po : nullptr;
        HIP(hipMemsetAsync(states.ptr, 0, bytes, stream));
        if (tile == ordered_mode) {
            hipLaunchKernelGGL(ordered_attention<KV>, dim3(kNumQHeads, m, splits),
                               kOrderedThreads<KV>, 0, stream,
                               q.as<float>(), k.as<KV>(), v.as<KV>(), g.as<float>(), out, pm, pl, po,
                               pos, nullptr, slots, local, splits);
        } else if (tile == 2 || tile == 4 || tile == 8) {
            auto kernel = tile == 2 ? prefill_attention<KV, 8, 2>
                                    : (tile == 4 ? prefill_attention<KV, 8, 4>
                                                 : prefill_attention<KV, 8, 8>);
            if constexpr (std::is_same_v<KV, __half>) {
                if (paired)
                    kernel = tile == 4 ? prefill_attention<KV, 8, 4, true>
                                       : prefill_attention<KV, 8, 8, true>;
            }
            hipLaunchKernelGGL(kernel, dim3(kNumKVHeads, (m + tile - 1) / tile, splits),
                               kHeadsPerKV * 8 * tile, 0, stream, q.as<float>(), k.as<KV>(),
                               v.as<KV>(), g.as<float>(), out, pm, pl, po, pos, slots, local, splits, m);
        } else if (tile == runtime_mode)
            launch_prefill_attention(stream, q.as<float>(), k.as<KV>(), v.as<KV>(), g.as<float>(), out,
                                     pm, pl, po, pos, m, slots, local, splits);
        else if (tile != reference_mode)
            throw std::invalid_argument("unknown prefill test configuration");
        else if constexpr (std::is_same_v<KV, __half>)
            hipLaunchKernelGGL(attention_fp16<4>, dim3(kNumQHeads / 4, m, splits), 256, 0, stream,
                               q.as<float>(), k.as<KV>(), v.as<KV>(), g.as<float>(), out, pm, pl, po,
                               pos, m, slots, local, splits);
        else
            hipLaunchKernelGGL(attention_global_q4<8>, dim3(kNumQHeads / 8, m, splits), 512, 0, stream,
                               q.as<float>(), k.as<KV>(), v.as<KV>(), g.as<float>(), out, pm, pl, po,
                               pos, m, slots, splits);
        HIP(hipGetLastError());
        std::vector<float> data(bytes / sizeof(float));
        HIP(hipMemcpyAsync(data.data(), states.ptr, bytes, hipMemcpyDeviceToHost, stream));
        HIP(hipStreamSynchronize(stream));
        return data;
    };
    auto reference = run(reference_mode);
    for (int tile : {runtime_mode, ordered_mode, 2, 4, 8})
        if (std::memcmp(run(tile).data(), reference.data(), bytes) != 0)
            throw std::runtime_error("prefill attention differs at pos " + std::to_string(pos) +
                                     " tile=" + std::to_string(tile) +
                                     " m=" + std::to_string(m));
    // Compare the final gated output, excluding split states with sentinel infinities.
    if (local && splits == 1) {
        for (int tile : {4, 8}) {
            auto err = error(run(tile, true), reference);
            if (!(err.rel_l2 < 1e-5))
                throw std::runtime_error("paired prefill rel_l2=" + std::to_string(err.rel_l2));
            std::cout << "{\"case\":\"prefill_swa\",\"pos\":" << pos << ",\"m\":" << m
                      << ",\"tile_q\":" << tile << ",\"fdot2\":1,\"out_rel_l2\":" << err.rel_l2 << "}\n";
        }
    }
}

void cpu_qkv_norm_rope(const std::vector<float> &qkvg, int pos_base, int m, bool local,
                       std::vector<float> &q_out, std::vector<float> &k_out,
                       std::vector<float> &v_out) {
    q_out.resize(size_t(m) * kNumQHeads * kHeadDim);
    k_out.resize(size_t(m) * kNumKVHeads * kHeadDim);
    v_out.resize(size_t(m) * kNumKVHeads * kHeadDim);
    for (int tok = 0; tok < m; ++tok) {
        int pos = pos_base + tok;
        const float *row = qkvg.data() + size_t(tok) * kQkvgCols;
        auto norm_rope = [&](const float *src, float *dst, int heads, float scale) {
            for (int h = 0; h < heads; ++h) {
                const float *in = src + h * kHeadDim;
                float *out = dst + h * kHeadDim;
                double sq = 0.0;
                for (int i = 0; i < kHeadDim; ++i)
                    sq += double(in[i]) * double(in[i]);
                float inv = float(1.0 / std::sqrt(sq / kHeadDim + 1e-5)) * scale;
                for (int j = 0; j < 64; ++j) {
                    float a = in[j] * inv;
                    float b = in[j + 64] * inv;
                    if (local) {
                        double angle = double(pos) * std::pow(double(kRopeTheta), -double(j) / 64.0);
                        float c = float(std::cos(angle)), s = float(std::sin(angle));
                        out[j] = a * c - b * s;
                        out[j + 64] = b * c + a * s;
                    } else {
                        out[j] = a;
                        out[j + 64] = b;
                    }
                }
            }
        };
        norm_rope(row, q_out.data() + size_t(tok) * kNumQHeads * kHeadDim, kNumQHeads, kQScale);
        norm_rope(row + 4096, k_out.data() + size_t(tok) * kNumKVHeads * kHeadDim, kNumKVHeads,
                  1.0f);
        std::copy(row + 4096 + 256, row + 4096 + 512,
                  v_out.data() + size_t(tok) * kNumKVHeads * kHeadDim);
    }
}

void cpu_attention_gated(const std::vector<float> &q, const std::vector<__half> &k_cache,
                         const std::vector<__half> &v_cache, const std::vector<float> &qkvg,
                         int pos_base, int m, int slots, bool local, std::vector<float> &out) {
    out.assign(size_t(m) * kNumQHeads * kHeadDim, 0.0f);
    for (int tok = 0; tok < m; ++tok) {
        int pos = pos_base + tok;
        int start = (local && pos >= window) ? (pos - window + 1) : 0;
        for (int h = 0; h < kNumQHeads; ++h) {
            int kv_h = h / (kNumQHeads / kNumKVHeads);
            const float *qp = q.data() + (size_t(tok) * kNumQHeads + h) * kHeadDim;
            std::vector<double> scores;
            scores.reserve(pos - start + 1);
            double max_s = -1e300;
            for (int t = start; t <= pos; ++t) {
                int slot = local ? (t % slots) : t;
                const __half *kp = k_cache.data() + (size_t(slot) * kNumKVHeads + kv_h) * kHeadDim;
                double dot = 0.0;
                for (int d = 0; d < kHeadDim; ++d)
                    dot += double(qp[d]) * double(__half2float(kp[d]));
                dot *= double(kInvSqrtHeadDim);
                scores.push_back(dot);
                if (dot > max_s)
                    max_s = dot;
            }
            double sum_e = 0.0;
            std::vector<double> acc(kHeadDim, 0.0);
            for (int t = start; t <= pos; ++t) {
                double p = std::exp(scores[t - start] - max_s);
                sum_e += p;
                int slot = local ? (t % slots) : t;
                const __half *vp = v_cache.data() + (size_t(slot) * kNumKVHeads + kv_h) * kHeadDim;
                for (int d = 0; d < kHeadDim; ++d)
                    acc[d] += p * double(__half2float(vp[d]));
            }
            const float *gate = qkvg.data() + size_t(tok) * kQkvgCols + 4096 + 512 + h * kHeadDim;
            float *dst = out.data() + (size_t(tok) * kNumQHeads + h) * kHeadDim;
            for (int d = 0; d < kHeadDim; ++d) {
                float g = 1.0f / (1.0f + std::exp(-gate[d]));
                dst[d] = float(acc[d] / sum_e) * g;
            }
        }
    }
}

template <class Launcher> double measure_us(Launcher &&launch, hipStream_t stream, double &p95) {
    for (unsigned i = 0; i < kWarmup; ++i)
        launch();
    HIP(hipStreamSynchronize(stream));
    std::vector<double> samples;
    samples.reserve(kRepeats);
    Event s, e;
    for (unsigned i = 0; i < kRepeats; ++i) {
        HIP(hipEventRecord(s.handle, stream));
        launch();
        HIP(hipEventRecord(e.handle, stream));
        HIP(hipEventSynchronize(e.handle));
        float ms = 0;
        HIP(hipEventElapsedTime(&ms, s.handle, e.handle));
        samples.push_back(double(ms) * 1000.0);
    }
    auto t = timing(samples);
    p95 = t.p95;
    return t.p50;
}

void verify_and_bench(const char *label, bool local, int capacity, int chunk, int pos_base, int m,
                      int splits) {
    Stream stream;
    Plan plan(capacity, chunk);
    int slots = local ? plan.ring : capacity;
    uint32_t rng = 906u + uint32_t(pos_base * 17 + m * 31 + (local ? 1 : 2));

    // Pre-populate KV cache up to pos_base (simulating prior tokens including ring wraps).
    std::vector<__half> h_k(size_t(slots) * kNumKVHeads * kHeadDim);
    std::vector<__half> h_v(size_t(slots) * kNumKVHeads * kHeadDim);
    for (auto &x : h_k)
        x = __float2half(rand_f32(rng) * 0.5f);
    for (auto &x : h_v)
        x = __float2half(rand_f32(rng) * 0.5f);

    std::vector<float> h_qkvg(size_t(m) * kQkvgCols);
    for (auto &x : h_qkvg)
        x = rand_f32(rng);

    Buffer d_qkvg, d_q, d_k, d_v, d_out, d_pm, d_pl, d_po;
    upload(d_qkvg, h_qkvg, stream.handle);
    upload(d_k, h_k, stream.handle);
    upload(d_v, h_v, stream.handle);
    d_q.allocate(size_t(m) * kNumQHeads * kHeadDim * sizeof(float));
    d_out.allocate(size_t(m) * kNumQHeads * kHeadDim * sizeof(float));
    d_pm.allocate(size_t(m) * kNumQHeads * splits * sizeof(float));
    d_pl.allocate(size_t(m) * kNumQHeads * splits * sizeof(float));
    d_po.allocate(size_t(m) * kNumQHeads * splits * kHeadDim * sizeof(float));

    // Step 1: QK norm + RoPE + KV write on GPU.
    Buffer d_rope_freq;
    d_rope_freq.allocate(64 * sizeof(double));
    hipLaunchKernelGGL(init_rope_freq, dim3(1), dim3(64), 0, stream.handle,
                       d_rope_freq.as<double>());
    hipLaunchKernelGGL(qkv_norm_rope_kv_write, dim3(36, m), dim3(64), 0, stream.handle,
                       d_qkvg.as<float>(), d_q.as<float>(), d_k.as<__half>(), d_v.as<__half>(),
                       pos_base, m, slots, local, d_rope_freq.as<double>());
    HIP(hipStreamSynchronize(stream.handle));

    // Verify Q and written K/V against CPU oracle.
    std::vector<float> gpu_q(size_t(m) * kNumQHeads * kHeadDim);
    HIP(hipMemcpy(gpu_q.data(), d_q.ptr, gpu_q.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP(hipMemcpy(h_k.data(), d_k.ptr, h_k.size() * sizeof(__half), hipMemcpyDeviceToHost));
    HIP(hipMemcpy(h_v.data(), d_v.ptr, h_v.size() * sizeof(__half), hipMemcpyDeviceToHost));

    std::vector<float> cpu_q, cpu_k, cpu_v;
    cpu_qkv_norm_rope(h_qkvg, pos_base, m, local, cpu_q, cpu_k, cpu_v);
    auto q_err = error(gpu_q, cpu_q);
    if (q_err.rel_l2 > 1e-5)
        throw std::runtime_error(std::string(label) + " Q norm/RoPE rel_l2=" +
                                 std::to_string(q_err.rel_l2));

    // Compute CPU attention oracle using the exact FP16 KV cache state after write.
    std::vector<float> cpu_out;
    cpu_attention_gated(cpu_q, h_k, h_v, h_qkvg, pos_base, m, slots, local, cpu_out);

    // The graph gets position from device memory. Compare the deployed
    // path with one FP32 head before the final reduction can hide a mismatch.
    if (m == 1 && splits > 1) {
        Buffer position;
        const std::vector<int32_t> device_pos{pos_base};
        upload(position, device_pos, stream.handle);
        auto partials = [&](bool deployed) {
            size_t count = size_t(kNumQHeads) * splits;
            std::vector<float> values(count * (kHeadDim + 2));
            HIP(hipMemsetAsync(d_pm.ptr, 0xff, count * sizeof(float), stream.handle));
            HIP(hipMemsetAsync(d_pl.ptr, 0xff, count * sizeof(float), stream.handle));
            HIP(hipMemsetAsync(d_po.ptr, 0xff, count * kHeadDim * sizeof(float), stream.handle));
            if (deployed) {
                launch_wave_attention(stream.handle, d_q.as<float>(), d_k.as<__half>(),
                                      d_v.as<__half>(), d_pm.as<float>(), d_pl.as<float>(),
                                      d_po.as<float>(), 0, position.as<int32_t>(), slots, local, splits);
            } else {
                hipLaunchKernelGGL(wave_attention<__half>, dim3(kNumQHeads, 1, splits), 64, 0,
                                   stream.handle, d_q.as<float>(), d_k.as<__half>(), d_v.as<__half>(),
                                   d_pm.as<float>(), d_pl.as<float>(), d_po.as<float>(),
                                   pos_base, nullptr, slots, local, splits);
            }
            HIP(hipGetLastError());
            HIP(hipMemcpyAsync(values.data(), d_pm.ptr, count * sizeof(float),
                               hipMemcpyDeviceToHost, stream.handle));
            HIP(hipMemcpyAsync(values.data() + count, d_pl.ptr, count * sizeof(float),
                               hipMemcpyDeviceToHost, stream.handle));
            HIP(hipMemcpyAsync(values.data() + 2 * count, d_po.ptr, count * kHeadDim * sizeof(float),
                               hipMemcpyDeviceToHost, stream.handle));
            HIP(hipStreamSynchronize(stream.handle));
            return values;
        };
        auto ref = partials(false), got = partials(true);
        if (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)))
            throw std::runtime_error(std::string(label) + " wave partials differ");
    }

    auto test_heads = [&]<int H, bool Wave = false, bool Paired = false>() {
        auto launch = [&]() {
            if constexpr (Wave) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(wave_attention<__half, H, Paired>),
                                   dim3(kNumQHeads / H, 1, splits), 64, 0, stream.handle,
                                   d_q.as<float>(), d_k.as<__half>(), d_v.as<__half>(),
                                   d_pm.as<float>(), d_pl.as<float>(), d_po.as<float>(),
                                   pos_base, nullptr, slots, local, splits);
            } else {
                dim3 grid(kNumQHeads / H, m, splits);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(attention_fp16<H>), grid, dim3(H * 64), 0,
                                   stream.handle, d_q.as<float>(), d_k.as<__half>(), d_v.as<__half>(),
                                   splits == 1 ? d_qkvg.as<float>() : nullptr, d_out.as<float>(),
                                   d_pm.as<float>(), d_pl.as<float>(), d_po.as<float>(), pos_base, m,
                                   slots, local, splits);
            }
            if (splits > 1) {
                hipLaunchKernelGGL(attention_splitk_reduce, dim3(kNumQHeads, m), kHeadDim, 0,
                                   stream.handle, d_pm.as<float>(), d_pl.as<float>(), d_po.as<float>(),
                                   d_qkvg.as<float>(), d_out.as<float>(), m, splits);
            }
        };
        launch();
        HIP(hipStreamSynchronize(stream.handle));
        std::vector<float> gpu_out(cpu_out.size());
        HIP(hipMemcpy(gpu_out.data(), d_out.ptr, gpu_out.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
        auto err = error(gpu_out, cpu_out);
        if (!std::isfinite(err.rel_l2) || err.rel_l2 >= (Wave && local ? 1e-5 : 1e-4))
            throw std::runtime_error(std::string(label) + " H=" + std::to_string(H) +
                                     " rel_l2=" + std::to_string(err.rel_l2));

        double p95 = 0;
        double p50 = measure_us(launch, stream.handle, p95);
        hipFuncAttributes attr{};
        if constexpr (Wave)
            HIP(hipFuncGetAttributes(&attr,
                                     reinterpret_cast<const void *>(wave_attention<__half, H, Paired>)));
        else
            HIP(hipFuncGetAttributes(&attr, reinterpret_cast<const void *>(attention_fp16<H>)));
        std::cout << std::fixed << std::setprecision(4) << "{\"case\":\"" << label
                  << "\",\"local\":" << (local ? "true" : "false") << ",\"pos\":" << pos_base
                  << ",\"m\":" << m << ",\"splits\":" << splits << ",\"wave\":" << Wave
                  << ",\"fdot2\":" << Paired << ",\"heads_per_block\":" << H
                  << ",\"q_rel_l2\":" << std::scientific << q_err.rel_l2
                  << ",\"out_rel_l2\":" << err.rel_l2 << ",\"out_max_abs\":" << err.max_abs
                  << std::fixed << std::setprecision(3) << ",\"gpu_p50_us\":" << p50
                  << ",\"gpu_p95_us\":" << p95 << ",\"vgpr\":" << attr.numRegs
                  << ",\"lds\":" << attr.sharedSizeBytes << ",\"local_mem\":" << attr.localSizeBytes
                  << "}\n";
    };

    if (m == 1 && splits > 1) {
        test_heads.template operator()<1, true>();
        if (local && pos_base >= 512) {
            test_heads.template operator()<2, true>();
            test_heads.template operator()<2, true, true>();
            test_heads.template operator()<4, true, true>();
        }
    }
    test_heads.template operator()<1>();
    test_heads.template operator()<2>();
    test_heads.template operator()<4>();
    test_heads.template operator()<8>();
}

template <class KV>
void bench_prefill_fa2(const char *label, int pos, int m, int splits, bool local) {
    Stream st;
    auto stream = st.handle;
    int slots = local ? window + m : pos + m;
    int count = m * kNumQHeads * splits;
    uint32_t seed = 906u + uint32_t(pos * 13 + m * 7 + (local ? 1 : 2));
    auto input = [&](int n) {
        std::vector<float> x(n);
        for (float &v : x)
            v = rand_f32(seed) * 0.5f;
        return x;
    };
    auto cache = [&]() {
        auto x = input(slots * kNumKVHeads * kHeadDim);
        if constexpr (std::is_same_v<KV, __half>) {
            std::vector<__half> h(x.size());
            std::transform(x.begin(), x.end(), h.begin(), [](float a) { return __float2half(a); });
            return h;
        } else {
            std::vector<KvQ4Group> h(x.size() / kKvQ4GroupSize);
            for (size_t i = 0; i < h.size(); ++i)
                kv_q4_quantize_group(x.data() + i * kKvQ4GroupSize, h[i]);
            return h;
        }
    };
    auto queries = input(m * kNumQHeads * kHeadDim);
    auto gates = input(m * kQkvgCols);
    auto keys = cache(), values = cache();
    Buffer q, g, k, v, d_pm, d_pl, d_po, d_out;
    upload(q, queries, stream);
    upload(g, gates, stream);
    upload(k, keys, stream);
    upload(v, values, stream);
    d_pm.allocate(size_t(count) * sizeof(float));
    d_pl.allocate(size_t(count) * sizeof(float));
    d_po.allocate(size_t(count) * kHeadDim * sizeof(float));
    d_out.allocate(size_t(m) * kNumQHeads * kHeadDim * sizeof(float));

    auto run_and_measure = [&](const char *variant, auto launch_attn, const void *fn_ptr,
                               const std::vector<float> *ref_out) {
        auto launch = [&]() {
            launch_attn();
            if (splits > 1) {
                hipLaunchKernelGGL(attention_splitk_reduce, dim3(kNumQHeads, m), kHeadDim, 0,
                                   stream, d_pm.as<float>(), d_pl.as<float>(), d_po.as<float>(),
                                   g.as<float>(), d_out.as<float>(), m, splits);
            }
        };
        launch();
        HIP(hipGetLastError());
        HIP(hipStreamSynchronize(stream));
        std::vector<float> out(size_t(m) * kNumQHeads * kHeadDim);
        HIP(hipMemcpy(out.data(), d_out.ptr, out.size() * sizeof(float), hipMemcpyDeviceToHost));
        double rel = 0.0, max_a = 0.0;
        if (ref_out) {
            auto err = error(out, *ref_out);
            rel = err.rel_l2;
            max_a = err.max_abs;
            if (!std::isfinite(rel) || rel >= 1e-3)
                throw std::runtime_error(std::string(label) + " " + variant +
                                         " rel_l2=" + std::to_string(rel));
        }
        double p95 = 0.0;
        double p50 = measure_us(launch, stream, p95);
        hipFuncAttributes attr{};
        HIP(hipFuncGetAttributes(&attr, fn_ptr));
        std::cout << std::fixed << std::setprecision(4) << "{\"case\":\"" << label
                  << "\",\"variant\":\"" << variant << "\",\"local\":" << (local ? "true" : "false")
                  << ",\"pos\":" << pos << ",\"m\":" << m << ",\"splits\":" << splits
                  << ",\"rel_l2\":" << std::scientific << rel << ",\"max_abs\":" << max_a
                  << std::fixed << std::setprecision(2) << ",\"gpu_p50_us\":" << p50
                  << ",\"gpu_p95_us\":" << p95 << ",\"vgpr\":" << attr.numRegs
                  << ",\"lds\":" << attr.sharedSizeBytes << ",\"local_mem\":" << attr.localSizeBytes
                  << "}\n";
        return out;
    };

    auto ref_out = run_and_measure(
        "ref_fp32",
        [&]() {
            if constexpr (std::is_same_v<KV, __half>)
                hipLaunchKernelGGL(attention_fp16<4>, dim3(kNumQHeads / 4, m, splits), 256, 0,
                                   stream, q.as<float>(), k.as<KV>(), v.as<KV>(),
                                   splits == 1 ? g.as<float>() : nullptr, d_out.as<float>(),
                                   d_pm.as<float>(), d_pl.as<float>(), d_po.as<float>(), pos, m,
                                   slots, local, splits);
            else
                hipLaunchKernelGGL(attention_global_q4<8>, dim3(kNumQHeads / 8, m, splits), 512, 0,
                                   stream, q.as<float>(), k.as<KV>(), v.as<KV>(),
                                   splits == 1 ? g.as<float>() : nullptr, d_out.as<float>(),
                                   d_pm.as<float>(), d_pl.as<float>(), d_po.as<float>(), pos, m,
                                   slots, splits);
        },
        std::is_same_v<KV, __half> ? reinterpret_cast<const void *>(attention_fp16<4>)
                                   : reinterpret_cast<const void *>(attention_global_q4<8>),
        nullptr);

    auto test_fixed = [&]<int TQ>() {
        run_and_measure(
            TQ == 2 ? "fixed_t2" : "fixed_t1",
            [&]() {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(prefill_attention<KV, 8, TQ>),
                                   dim3(kNumKVHeads, (m + TQ - 1) / TQ, splits),
                                   kHeadsPerKV * 8 * TQ, 0, stream, q.as<float>(), k.as<KV>(),
                                   v.as<KV>(), g.as<float>(), d_out.as<float>(), d_pm.as<float>(),
                                   d_pl.as<float>(), d_po.as<float>(), pos, slots, local, splits,
                                   m);
            },
            reinterpret_cast<const void *>(prefill_attention<KV, 8, TQ>), &ref_out);
    };
    auto test_fa2_s = [&]<int TK, int BT>(const char *name) {
        constexpr int TQ = BT / (kHeadsPerKV * 8);
        run_and_measure(
            name,
            [&]() {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(prefill_attention_fa2_s<KV, TK, BT>),
                                   dim3(kNumKVHeads, (m + TQ - 1) / TQ, splits), BT, 0,
                                   stream, q.as<float>(), k.as<KV>(), v.as<KV>(), g.as<float>(),
                                   d_out.as<float>(), d_pm.as<float>(), d_pl.as<float>(),
                                   d_po.as<float>(), pos, slots, local, splits, m, nullptr, 0);
            },
            reinterpret_cast<const void *>(prefill_attention_fa2_s<KV, TK, BT>), &ref_out);
    };
    test_fixed.template operator()<2>();
    test_fa2_s.template operator()<32, 512>("fa2_t4_k32");
    test_fa2_s.template operator()<64, 512>("fa2_t4_k64");
}

void bench_fa2_q4_verify_and_prefill(const char *label, int pos, int m, int splits, bool is_verify, bool bench_lds = false) {
    Stream st;
    auto stream = st.handle;
    int slots = pos + m;
    size_t max_splits = std::max(splits, 256);
    size_t count = size_t(m) * kNumQHeads * max_splits;
    uint32_t seed = 906u + uint32_t(pos * 13 + m * 29 + splits * 7);
    auto rand_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (float &x : v)
            x = rand_f32(seed);
        return v;
    };
    auto make_q4 = [&]() {
        auto x = rand_vec(size_t(slots) * kNumKVHeads * kHeadDim);
        std::vector<KvQ4Group> h(x.size() / kKvQ4GroupSize);
        for (size_t i = 0; i < h.size(); ++i)
            kv_q4_quantize_group(x.data() + i * kKvQ4GroupSize, h[i]);
        return h;
    };
    auto queries = rand_vec(size_t(m) * kNumQHeads * kHeadDim);
    auto gates = std::vector<float>(size_t(m) * kQkvgCols, 0.0f);
    auto keys = make_q4();
    auto vals = make_q4();
    Buffer d_q, d_g, d_k, d_v, d_pm, d_pl, d_po, d_out;
    upload(d_q, queries, stream);
    upload(d_g, gates, stream);
    upload(d_k, keys, stream);
    upload(d_v, vals, stream);
    d_pm.allocate(count * sizeof(float));
    d_pl.allocate(count * sizeof(float));
    d_po.allocate(count * kHeadDim * sizeof(float));
    d_out.allocate(size_t(m) * kNumQHeads * kHeadDim * sizeof(float));

    auto run_reduced = [&](const char *variant, int sp, auto &&launch, const void *fn_ptr,
                           const std::vector<float> *ref, double ref_p50) {
        auto run_all = [&]() {
            launch();
            if (sp > 1)
                hipLaunchKernelGGL(attention_splitk_reduce, dim3(kNumQHeads, unsigned(m)), kHeadDim,
                                   0, stream, d_pm.as<float>(), d_pl.as<float>(), d_po.as<float>(),
                                   d_g.as<float>(), d_out.as<float>(), m, sp);
        };
        HIP(hipMemsetAsync(d_out.ptr, 0, size_t(m) * kNumQHeads * kHeadDim * sizeof(float), stream));
        run_all();
        HIP(hipGetLastError());
        std::vector<float> out(size_t(m) * kNumQHeads * kHeadDim);
        HIP(hipMemcpyAsync(out.data(), d_out.ptr, out.size() * sizeof(float), hipMemcpyDeviceToHost,
                           stream));
        HIP(hipStreamSynchronize(stream));
        double rel = 0.0;
        if (ref) {
            const std::string name(variant);
            const bool approx = name.size() > 3 && name.compare(name.size() - 3, 3, "_i8") == 0;
            if (!approx && !is_verify &&
                std::memcmp(out.data(), ref->data(), out.size() * sizeof(float)))
                throw std::runtime_error(std::string(label) + " FA2 pair unroll changed output");
            auto e = error(out, *ref);
            rel = e.rel_l2;
            if (!(rel < (approx ? 2e-2 : 1e-3)))
                throw std::runtime_error(std::string(label) + " " + variant +
                                         " rel_l2=" + std::to_string(rel));
        }
        double p95 = 0.0;
        double p50 = measure_us(run_all, stream, p95);
        hipFuncAttributes attr{};
        HIP(hipFuncGetAttributes(&attr, fn_ptr));
        if (attr.localSizeBytes != 0)
            throw std::runtime_error(std::string(label) + " " + variant + " spilled local_mem=" +
                                     std::to_string(attr.localSizeBytes));
        double sp_ratio = ref_p50 > 0.0 ? ref_p50 / p50 : 1.0;
        std::cout << std::fixed << std::setprecision(2) << "{\"case\":\"" << label
                  << "\",\"variant\":\"" << variant << "\",\"pos\":" << pos << ",\"m\":" << m
                  << ",\"splits\":" << sp << ",\"rel_l2\":" << std::scientific << rel
                  << std::fixed << std::setprecision(2) << ",\"gpu_p50_us\":" << p50
                  << ",\"gpu_p95_us\":" << p95 << ",\"speedup\":" << sp_ratio
                  << ",\"vgpr\":" << attr.numRegs << ",\"lds\":" << attr.sharedSizeBytes
                  << ",\"local_mem\":" << attr.localSizeBytes << "}\n";
        return std::pair<std::vector<float>, double>{std::move(out), p50};
    };

    std::vector<float> ref_out;
    double ref_p50 = 0.0;
    if (is_verify) {
        auto r = run_reduced(
            "verify_h2", splits,
            [&]() {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(wave_attention_verify<KvQ4Group, 2>),
                                   dim3(unsigned(m), kNumQHeads / 2, unsigned(splits)), 64, 0,
                                   stream, d_q.as<float>(), d_k.as<KvQ4Group>(), d_v.as<KvQ4Group>(),
                                   d_pm.as<float>(), d_pl.as<float>(), d_po.as<float>(), pos, slots,
                                   false, splits, nullptr);
            },
            reinterpret_cast<const void *>(wave_attention_verify<KvQ4Group, 2>), nullptr, 0.0);
        ref_out = std::move(r.first);
        ref_p50 = r.second;
    } else {
        auto r = run_reduced(
            "fa2_t4_k64_unroll1", splits,
            [&]() {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(prefill_attention_fa2_s<KvQ4Group, 64, 512, 1>),
                                   dim3(kNumKVHeads, unsigned((m + 3) / 4), unsigned(splits)), 512,
                                   0, stream, d_q.as<float>(), d_k.as<KvQ4Group>(),
                                   d_v.as<KvQ4Group>(), d_g.as<float>(), d_out.as<float>(),
                                   d_pm.as<float>(), d_pl.as<float>(), d_po.as<float>(), pos, slots,
                                   false, splits, m, nullptr, 0);
            },
            reinterpret_cast<const void *>(prefill_attention_fa2_s<KvQ4Group, 64, 512, 1>), nullptr,
            0.0);
        ref_out = std::move(r.first);
        ref_p50 = r.second;
    }

    if (bench_lds) {
        auto test = [&]<int Layout>(const char *name) {
            auto kernel = prefill_attention_fa2_s<KvQ4Group, 64, 512, 8, false, false, false, Layout>;
            run_reduced(name, splits, [&]() {
                hipLaunchKernelGGL(kernel, dim3(kNumKVHeads, unsigned((m + 3) / 4), unsigned(splits)),
                                   512, 0, stream, d_q.as<float>(), d_k.as<KvQ4Group>(),
                                   d_v.as<KvQ4Group>(), d_g.as<float>(), d_out.as<float>(),
                                   d_pm.as<float>(), d_pl.as<float>(), d_po.as<float>(), pos, slots,
                                   false, splits, m, nullptr, 0);
            }, reinterpret_cast<const void *>(kernel), &ref_out, ref_p50);
        };
        test.template operator()<0>("baseline");
        test.template operator()<1>("xor_k");
        test.template operator()<2>("xor_v");
        test.template operator()<3>("xor_kv");
        return;
    }

    auto test_sp = [&](int sp) {
        if (!is_verify) {
            run_reduced(
                "fa2_t4_k64_i8", sp,
                [&]() {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(prefill_attention_fa2_s<KvQ4Group, 64, 512, 8, false, true>),
                        dim3(kNumKVHeads, unsigned((m + 3) / 4), unsigned(sp)), 512, 0, stream,
                        d_q.as<float>(), d_k.as<KvQ4Group>(), d_v.as<KvQ4Group>(), d_g.as<float>(),
                        d_out.as<float>(), d_pm.as<float>(), d_pl.as<float>(), d_po.as<float>(),
                        pos, slots, false, sp, m, nullptr, 0);
                },
                reinterpret_cast<const void *>(
                    prefill_attention_fa2_s<KvQ4Group, 64, 512, 8, false, true>),
                &ref_out, ref_p50);
        }
        if (is_verify) {
            run_reduced(
                "fa2_t4_k32", sp,
                [&]() {
                    hipLaunchKernelGGL(HIP_KERNEL_NAME(prefill_attention_fa2_s<KvQ4Group, 32, 512>),
                                       dim3(kNumKVHeads, unsigned((m + 3) / 4), unsigned(sp)), 512,
                                       0, stream, d_q.as<float>(), d_k.as<KvQ4Group>(),
                                       d_v.as<KvQ4Group>(), d_g.as<float>(), d_out.as<float>(),
                                       d_pm.as<float>(), d_pl.as<float>(), d_po.as<float>(), pos,
                                       slots, false, sp, m, nullptr, 0);
                },
                reinterpret_cast<const void *>(prefill_attention_fa2_s<KvQ4Group, 32, 512>),
                &ref_out, ref_p50);
        }
        run_reduced(
            "fa2_t4_k64", sp,
            [&]() {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(prefill_attention_fa2_s<KvQ4Group, 64, 512>),
                                   dim3(kNumKVHeads, unsigned((m + 3) / 4), unsigned(sp)), 512, 0,
                                   stream, d_q.as<float>(), d_k.as<KvQ4Group>(), d_v.as<KvQ4Group>(),
                                   d_g.as<float>(), d_out.as<float>(), d_pm.as<float>(),
                                   d_pl.as<float>(), d_po.as<float>(), pos, slots, false, sp, m, nullptr, 0);
            },
            reinterpret_cast<const void *>(prefill_attention_fa2_s<KvQ4Group, 64, 512>), &ref_out,
            ref_p50);
    };

    if (is_verify) {
        if (pos >= 131072) {
            test_sp(64);
            test_sp(128);
            test_sp(256);
        } else if (pos >= 32768) {
            test_sp(64);
            test_sp(128);
        } else {
            test_sp(splits);
        }
    } else {
        test_sp(splits);
    }
}

// Batch invariance of the fixed-segment Global Q4 kernel: partials of row t computed inside an
// M-row verify block (TileQ=4) must equal bit for bit the partials of the same row computed as
// an M=1 decode step (TileQ=1, position from device memory).
void check_invariant(int pos, int m, int shift) {
    Stream st;
    auto stream = st.handle;
    const int splits = 1 << shift, seg = inv_segment_keys(pos, shift);
    if (inv_segment_keys(pos + m - 1, shift) != seg)
        throw std::runtime_error("test rows cross an octave");
    const int slots = pos + m;
    uint32_t seed = 4242u + uint32_t(pos * 3 + m);
    auto rand_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (float &x : v)
            x = rand_f32(seed);
        return v;
    };
    auto make_q4 = [&]() {
        auto x = rand_vec(size_t(slots) * kNumKVHeads * kHeadDim);
        std::vector<KvQ4Group> h(x.size() / kKvQ4GroupSize);
        for (size_t i = 0; i < h.size(); ++i)
            kv_q4_quantize_group(x.data() + i * kKvQ4GroupSize, h[i]);
        return h;
    };
    auto q = rand_vec(size_t(m) * kNumQHeads * kHeadDim);
    auto keys = make_q4(), vals = make_q4();
    Buffer d_q, d_k, d_v, d_pos;
    upload(d_q, q, stream);
    upload(d_k, keys, stream);
    upload(d_v, vals, stream);
    d_pos.allocate(sizeof(int32_t));
    const size_t states = size_t(kNumQHeads) * splits;
    Buffer pm_a, pl_a, po_a, pm_b, pl_b, po_b;
    pm_a.allocate(size_t(m) * states * 4);
    pl_a.allocate(size_t(m) * states * 4);
    po_a.allocate(size_t(m) * states * kHeadDim * 4);
    pm_b.allocate(states * 4);
    pl_b.allocate(states * 4);
    po_b.allocate(states * kHeadDim * 4);
    launch_fa2_inv(stream, d_q.as<float>(), d_k.as<KvQ4Group>(), d_v.as<KvQ4Group>(),
                   pm_a.as<float>(), pl_a.as<float>(), po_a.as<float>(), pos, nullptr, m, slots,
                   splits, seg);
    HIP(hipGetLastError());
    HIP(hipStreamSynchronize(stream));
    auto fetch = [&](const Buffer &b, size_t off, size_t n) {
        std::vector<float> h(n);
        HIP(hipMemcpy(h.data(), b.as<float>() + off, n * 4, hipMemcpyDeviceToHost));
        return h;
    };
    for (int t = 0; t < m; ++t) {
        int32_t row_pos = pos + t;
        HIP(hipMemcpy(d_pos.ptr, &row_pos, 4, hipMemcpyHostToDevice));
        launch_fa2_inv(stream, d_q.as<float>() + size_t(t) * kNumQHeads * kHeadDim,
                       d_k.as<KvQ4Group>(), d_v.as<KvQ4Group>(), pm_b.as<float>(), pl_b.as<float>(),
                       po_b.as<float>(), 0, d_pos.as<int32_t>(), 1, slots, splits, seg);
        HIP(hipGetLastError());
        HIP(hipStreamSynchronize(stream));
        bool same = fetch(pm_b, 0, states) == fetch(pm_a, size_t(t) * states, states) &&
                    fetch(pl_b, 0, states) == fetch(pl_a, size_t(t) * states, states);
        auto a = fetch(po_a, size_t(t) * states * kHeadDim, states * kHeadDim);
        auto b = fetch(po_b, 0, states * kHeadDim);
        same = same && !std::memcmp(a.data(), b.data(), a.size() * 4);
        if (!same)
            throw std::runtime_error("batch invariance violated: pos=" + std::to_string(pos) +
                                     " m=" + std::to_string(m) + " row=" + std::to_string(t));
    }
    // Check the final output as well. A verify batch can straddle a compact
    // grid change. Match the engine's subdivision and its different M=1 reducer.
    constexpr size_t width = size_t(kNumQHeads) * kHeadDim;
    Buffer out;
    out.allocate(m * width * sizeof(float));
    auto reduce = [&](int first, int rows, int parts, bool decode) {
        auto kind = select_attention_reducer(decode, parts, false, false);
        launch_attention_reduce(stream, kind, pm_a.as<float>(), pl_a.as<float>(), po_a.as<float>(),
                                nullptr, out.as<float>() + first * width, rows, parts);
    };
    reduce(0, m, splits, false);
    HIP(hipStreamSynchronize(stream));
    auto full = fetch(out, 0, m * width);
    const AttentionPolicy inv_policy{true, true, shift, true};
    for (bool decode : {false, true}) {
        for (int first = 0; first < m;) {
            int rows = 1;
            int parts = resolve_attention_splits(pos + first, 1, inv_policy).global;
            if (!decode) {
                const auto step = next_attention_step(pos, m, first, false, true, 0, inv_policy);
                rows = step.rows;
                parts = step.splits;
            }
            launch_fa2_inv(stream, d_q.as<float>() + first * width, d_k.as<KvQ4Group>(),
                           d_v.as<KvQ4Group>(), pm_a.as<float>(), pl_a.as<float>(), po_a.as<float>(),
                           pos + first, nullptr, rows, slots, parts, seg);
            reduce(first, rows, parts, decode);
            first += rows;
        }
        HIP(hipGetLastError());
        HIP(hipStreamSynchronize(stream));
        auto compact = fetch(out, 0, m * width);
        if (std::memcmp(full.data(), compact.data(), full.size() * sizeof(float)))
            throw std::runtime_error("compact target/verify reduction mismatch");
    }
    std::cout << "{\"check\":\"invariant\",\"pos\":" << pos << ",\"m\":" << m
              << ",\"shift\":" << shift << ",\"seg_keys\":" << seg << ",\"bitwise_equal\":true}\n";
}

// One workgroup per (group, KV head). Forced: block 0, the `recent` blocks before the chunk and
// every block the chunk touches. Then `topk` highest scored older blocks. Output is ascending.
__global__ __launch_bounds__(1024) void sparse_select(const float *__restrict__ score,
                                                      int32_t *__restrict__ list, int pos, int m,
                                                      int topk, int recent) {
    __shared__ float val[kSparseMaxBlocks];
    __shared__ unsigned char flag[kSparseMaxBlocks];
    __shared__ float wv[16];
    __shared__ int wi[16];
    __shared__ int best_shared;
    __shared__ int scan[1024];
    const int g = blockIdx.x, kvh = blockIdx.y, tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const float *my_score = score + (size_t(kvh) * kSparseMaxGroups + g) * kSparseMaxBlocks;
    const int nbt = (pos + m + kSparseKeys - 1) / kSparseKeys;
    const int cand_end = max(pos / kSparseKeys - recent, 1);
    for (int b = tid; b < kSparseMaxBlocks; b += 1024) {
        flag[b] = (b == 0 || (b >= cand_end && b < nbt)) ? 1 : 0;
        val[b] = (b >= 1 && b < cand_end) ? my_score[b] : -INFINITY;
    }
    __syncthreads();
    for (int it = 0; it < topk; ++it) {
        float bv = -INFINITY;
        int bi = -1;
        for (int b = tid; b < cand_end; b += 1024)
            if (val[b] > bv) {
                bv = val[b];
                bi = b;
            }
#pragma unroll
        for (int d = 32; d > 0; d >>= 1) {
            float ov = __shfl_xor(bv, d);
            int oi = __shfl_xor(bi, d);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            wv[wave] = bv;
            wi[wave] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0];
            int i = wi[0];
            for (int w = 1; w < 16; ++w)
                if (wv[w] > v || (wv[w] == v && wi[w] >= 0 && (i < 0 || wi[w] < i))) {
                    v = wv[w];
                    i = wi[w];
                }
            best_shared = v > -INFINITY ? i : -1;
            if (best_shared >= 0) {
                flag[best_shared] = 1;
                val[best_shared] = -INFINITY;
            }
        }
        __syncthreads();
        if (best_shared < 0)
            break;
    }
    __syncthreads();
    int cnt = 0;
    for (int k = 0; k < 4; ++k)
        cnt += flag[tid * 4 + k];
    scan[tid] = cnt;
    __syncthreads();
    for (int off = 1; off < 1024; off <<= 1) {
        int add = tid >= off ? scan[tid - off] : 0;
        __syncthreads();
        scan[tid] += add;
        __syncthreads();
    }
    int pos_out = scan[tid] - cnt;
    int32_t *base = list + (size_t(kvh) * kSparseMaxGroups + g) * kSparseListStride;
    for (int k = 0; k < 4; ++k)
        if (flag[tid * 4 + k]) {
            if (pos_out < kSparseMaxSel)
                base[1 + pos_out] = tid * 4 + k;
            ++pos_out;
        }
    if (tid == 1023)
        base[0] = min(scan[1023], kSparseMaxSel);
}

// Compare the selector alone, including repeated scores and the capacity tail.
void check_sparse_select(int pos, int rows, bool bench) {
    Stream st;
    auto stream = st.handle;
    constexpr int m = 512;
    const int groups = bench ? m / rows : 4;
    const int topk = sparse_budget(pos);
    const int n = kNumKVHeads * kSparseMaxGroups;
    std::vector<float> scores(size_t(n) * kSparseMaxBlocks);
    uint32_t seed = 211u;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < kSparseMaxBlocks; ++j) {
            float v = rand_f32(seed);
            if (i % 4 == 0)
                v = j & 1 ? 0.0f : -0.0f;
            if (i % 4 == 1)
                v = float(j % 7) - 4;
            scores[size_t(i) * kSparseMaxBlocks + j] = v;
        }
    Buffer score, old_list, new_list;
    upload(score, scores, stream);
    const size_t bytes = size_t(n) * kSparseListStride * sizeof(int32_t);
    old_list.allocate(bytes);
    new_list.allocate(bytes);
    auto reference = [&] {
        hipLaunchKernelGGL(sparse_select, dim3(groups, kNumKVHeads), 1024, 0, stream,
                           score.as<float>(), old_list.as<int32_t>(), pos, m, topk, kSparseRecent);
    };
    auto candidate = [&] {
        launch_sparse_select(stream, groups, score.as<float>(), new_list.as<int32_t>(), pos, m, topk);
    };
    reference();
    candidate();
    HIP(hipGetLastError());
    HIP(hipStreamSynchronize(stream));
    std::vector<int32_t> a(bytes / 4), b(bytes / 4);
    HIP(hipMemcpy(a.data(), old_list.ptr, bytes, hipMemcpyDeviceToHost));
    HIP(hipMemcpy(b.data(), new_list.ptr, bytes, hipMemcpyDeviceToHost));
    for (int h = 0; h < kNumKVHeads; ++h)
        for (int g = 0; g < groups; ++g) {
            size_t start = (h * kSparseMaxGroups + g) * kSparseListStride;
            int count = a[start];
            if (count < 1 || count > kSparseMaxSel ||
                std::memcmp(a.data() + start, b.data() + start, (count + 1) * sizeof(int32_t)))
                throw std::runtime_error("Wave64 top-k list differs at " + std::to_string(pos));
        }
    if (bench) {
        double p95 = 0;
        auto base = measure_us(reference, stream, p95);
        auto wave = measure_us(candidate, stream, p95);
        std::cout << "{\"bench\":\"sparse_select\",\"pos\":" << pos << ",\"rows\":" << rows
                  << ",\"k\":" << topk << ",\"base_us\":" << base << ",\"wave_us\":" << wave
                  << ",\"wave_p95_us\":" << p95 << ",\"exact\":true}\n";
    }
}

// P15-06: GPU block scores and selection against a CPU reference, per KV head and row group. With
// `dense_check`, every block is selected and the sparse FA2 output must match dense FA2 (rel_l2 1e-3
// for the reordered FP32 partials, int8 QK 2e-2).
void check_sparse(int pos, int m, int topk, bool dense_check, int rows = 4) {
    Stream st;
    auto stream = st.handle;
    const int kv_end = pos + m, nb = (kv_end + kSparseKeys - 1) / kSparseKeys;
    const int groups = (m + rows - 1) / rows;
    uint32_t seed = 4242u + uint32_t(pos) + uint32_t(m);
    auto rand_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (float &x : v)
            x = rand_f32(seed);
        return v;
    };
    auto make_q4 = [&](std::vector<float> *deq) {
        auto x = rand_vec(size_t(kv_end) * kNumKVHeads * kHeadDim);
        std::vector<KvQ4Group> h(x.size() / kKvQ4GroupSize);
        if (deq)
            deq->resize(x.size());
        for (size_t i = 0; i < h.size(); ++i) {
            kv_q4_quantize_group(x.data() + i * kKvQ4GroupSize, h[i]);
            if (deq)
                kv_q4_dequantize_group(h[i], deq->data() + i * kKvQ4GroupSize);
        }
        return h;
    };
    std::vector<float> kdeq;
    auto keys = make_q4(&kdeq);
    auto vals = make_q4(nullptr);
    auto q = rand_vec(size_t(m) * kNumQHeads * kHeadDim);
    Buffer d_q, d_k, d_v, d_g, d_pm, d_pl, d_po, d_out, d_out_dense;
    upload(d_q, q, stream);
    upload(d_k, keys, stream);
    upload(d_v, vals, stream);
    std::vector<float> gate(size_t(m) * kQkvgCols, 0.0f);
    upload(d_g, gate, stream);
    SparseScratch sp(topk, kv_end, m, rows);
    // Prime the cache through a partial block, then append. A stale partial
    // or an off-by-one in the first dirty block will disagree with the CPU.
    sp.select(stream, d_k.as<KvQ4Group>(), d_q.as<float>(), pos - 17, 16);
    sp.truncate(pos);
    sp.select(stream, d_k.as<KvQ4Group>(), d_q.as<float>(), pos, m);
    HIP(hipStreamSynchronize(stream));
    std::vector<float> score(size_t(kNumKVHeads) * kSparseMaxGroups * kSparseMaxBlocks);
    std::vector<int32_t> list(size_t(kNumKVHeads) * kSparseMaxGroups * kSparseListStride);
    HIP(hipMemcpy(score.data(), sp.score.ptr, score.size() * 4, hipMemcpyDeviceToHost));
    HIP(hipMemcpy(list.data(), sp.list.ptr, list.size() * 4, hipMemcpyDeviceToHost));

    double worst = 0.0;
    int bad = 0;
    const int cand_end = std::max(pos / kSparseKeys - kSparseRecent, 1);
    for (int kvh = 0; kvh < kNumKVHeads; ++kvh) {
        std::vector<std::vector<float>> mn(nb, std::vector<float>(kHeadDim, INFINITY)),
            mx(nb, std::vector<float>(kHeadDim, -INFINITY));
        for (int key = 0; key < kv_end; ++key)
            for (int d = 0; d < kHeadDim; ++d) {
                float v = kdeq[(size_t(key) * kNumKVHeads + kvh) * kHeadDim + d];
                int b = key / kSparseKeys;
                mn[b][d] = std::min(mn[b][d], v);
                mx[b][d] = std::max(mx[b][d], v);
            }
        for (int g = 0; g < groups; ++g) {
            std::vector<double> cpu(nb, -1e300);
            const int row = g * rows;
            for (int hh = 0; hh < kHeadsPerKV; ++hh) {
                const float *qv = q.data() + (size_t(row) * kNumQHeads + kvh * kHeadsPerKV + hh) * kHeadDim;
                double n2 = 0;
                for (int d = 0; d < kHeadDim; ++d)
                    n2 += double(qv[d]) * qv[d];
                double inv = 1.0 / std::sqrt(n2 + 1e-12);
                for (int b = 0; b < nb; ++b) {
                    double a = 0;
                    for (int d = 0; d < kHeadDim; ++d)
                        a += (qv[d] > 0 ? qv[d] * mx[b][d] : qv[d] * mn[b][d]) * inv;
                    cpu[b] = std::max(cpu[b], a);
                }
            }
            const float *gs = score.data() + (size_t(kvh) * kSparseMaxGroups + g) * kSparseMaxBlocks;
            for (int b = 0; b < nb; ++b) {
                double err = std::fabs(gs[b] - cpu[b]) / std::max(1.0, std::fabs(cpu[b]));
                worst = std::max(worst, err);
                if (err > 2e-3)
                    ++bad;
            }
            const int32_t *l = list.data() + (size_t(kvh) * kSparseMaxGroups + g) * kSparseListStride;
            const int n = l[0];
            std::vector<char> in(nb, 0);
            for (int i = 0; i < n; ++i) {
                if (l[1 + i] < 0 || l[1 + i] >= nb || in[l[1 + i]] || (i && l[1 + i] <= l[i]))
                    throw std::runtime_error("sparse list not ascending/unique");
                in[l[1 + i]] = 1;
            }
            std::vector<double> cand;
            for (int b = 1; b < cand_end; ++b)
                cand.push_back(cpu[b]);
            std::sort(cand.rbegin(), cand.rend());
            const int want = std::min<int>(topk, int(cand.size()));
            const double kth = want ? cand[want - 1] : 1e300, tol = 2e-3 * std::max(1.0, std::fabs(kth));
            int extra = 0;
            for (int b = 0; b < nb; ++b) {
                bool forced = b == 0 || b >= cand_end;
                if (forced && !in[b])
                    throw std::runtime_error("sparse list misses a forced block");
                if (!forced && in[b]) {
                    ++extra;
                    if (cpu[b] < kth - tol)
                        throw std::runtime_error("sparse list keeps a low-scoring block");
                }
                if (!forced && !in[b] && cpu[b] > kth + tol)
                    throw std::runtime_error("sparse list drops a top-k block");
            }
            if (extra != want)
                throw std::runtime_error("sparse list top-k count " + std::to_string(extra) +
                                         " != " + std::to_string(want));
        }
    }
    if (bad)
        throw std::runtime_error("sparse block scores differ from CPU: " + std::to_string(bad));

    double rel_fp = -1, rel_i8 = -1;
    if (dense_check) {
        const int splits = kSparseSplits;
        const size_t states = size_t(m) * kNumQHeads * splits;
        d_pm.allocate(states * 4);
        d_pl.allocate(states * 4);
        d_po.allocate(states * kHeadDim * 4);
        d_out.allocate(size_t(m) * kNumQHeads * kHeadDim * 4);
        d_out_dense.allocate(size_t(m) * kNumQHeads * kHeadDim * 4);
        auto reduce = [&](Buffer &out) {
            hipLaunchKernelGGL(attention_splitk_reduce, dim3(kNumQHeads, m), kHeadDim, 0, stream,
                               d_pm.as<float>(), d_pl.as<float>(), d_po.as<float>(), d_g.as<float>(),
                               out.as<float>(), m, splits);
            HIP(hipStreamSynchronize(stream));
            std::vector<float> h(size_t(m) * kNumQHeads * kHeadDim);
            HIP(hipMemcpy(h.data(), out.ptr, h.size() * 4, hipMemcpyDeviceToHost));
            return h;
        };
        hipLaunchKernelGGL(HIP_KERNEL_NAME(prefill_attention_fa2_s<KvQ4Group, 64, 512, 8>),
                           dim3(kNumKVHeads, unsigned((m + 3) / 4), unsigned(splits)), 512, 0, stream,
                           d_q.as<float>(), d_k.as<KvQ4Group>(), d_v.as<KvQ4Group>(), d_g.as<float>(),
                           d_out_dense.as<float>(), d_pm.as<float>(), d_pl.as<float>(),
                           d_po.as<float>(), pos, kv_end, false, splits, m, nullptr, 0);
        auto dense = reduce(d_out_dense);
        sp.attend(stream, d_k.as<KvQ4Group>(), d_v.as<KvQ4Group>(), d_q.as<float>(),
                  d_g.as<float>(), d_out.as<float>(), d_pm.as<float>(), d_pl.as<float>(),
                  d_po.as<float>(), pos, kv_end, m, false);
        rel_fp = error(reduce(d_out), dense).rel_l2;
        if (rows == 4) {
            sp.attend(stream, d_k.as<KvQ4Group>(), d_v.as<KvQ4Group>(), d_q.as<float>(),
                      d_g.as<float>(), d_out.as<float>(), d_pm.as<float>(), d_pl.as<float>(),
                      d_po.as<float>(), pos, kv_end, m, true);
            rel_i8 = error(reduce(d_out), dense).rel_l2;
        }
        if (!(rel_fp < 1e-3) || !(rel_i8 < 2e-2))
            throw std::runtime_error("sparse FA2 differs from dense: " + std::to_string(rel_fp) +
                                     " int8 " + std::to_string(rel_i8));
    }
    std::cout << std::scientific << "{\"check\":\"sparse\",\"pos\":" << pos << ",\"m\":" << m
              << ",\"rows\":" << rows << ",\"topk\":" << topk << ",\"score_err\":" << worst << ",\"rel_fp\":" << rel_fp
              << ",\"rel_i8\":" << rel_i8 << ",\"ok\":true}\n";
}

// Causality: with the same keys and the same queries for rows [0, split), changing the queries of
// rows >= split must not change the outputs of rows < split (what prefix KV reuse relies on).
// Returns the number of early rows whose output differs bit for bit.
int check_sparse_causal(int pos, int m, int split, int topk, bool expect_causal, int rows = 4) {
    Stream st;
    auto stream = st.handle;
    const int kv_end = pos + m;
    uint32_t seed = 9001u + uint32_t(pos) + uint32_t(m);
    auto rand_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (float &x : v)
            x = rand_f32(seed);
        return v;
    };
    auto make_q4 = [&]() {
        auto x = rand_vec(size_t(kv_end) * kNumKVHeads * kHeadDim);
        std::vector<KvQ4Group> h(x.size() / kKvQ4GroupSize);
        for (size_t i = 0; i < h.size(); ++i)
            kv_q4_quantize_group(x.data() + i * kKvQ4GroupSize, h[i]);
        return h;
    };
    auto keys = make_q4(), vals = make_q4();
    auto qa = rand_vec(size_t(m) * kNumQHeads * kHeadDim);
    auto qb = qa;
    auto tail = rand_vec(size_t(m - split) * kNumQHeads * kHeadDim);
    std::copy(tail.begin(), tail.end(), qb.begin() + size_t(split) * kNumQHeads * kHeadDim);
    Buffer d_k, d_v, d_g, d_pm, d_pl, d_po, d_out;
    upload(d_k, keys, stream);
    upload(d_v, vals, stream);
    std::vector<float> gate(size_t(m) * kQkvgCols, 0.0f);
    upload(d_g, gate, stream);
    SparseScratch sp(topk, kv_end, m, rows);
    const int splits = kSparseSplits;
    const size_t states = size_t(m) * kNumQHeads * splits;
    d_pm.allocate(states * 4);
    d_pl.allocate(states * 4);
    d_po.allocate(states * kHeadDim * 4);
    d_out.allocate(size_t(m) * kNumQHeads * kHeadDim * 4);
    auto run = [&](const std::vector<float> &q) {
        Buffer d_q;
        upload(d_q, q, stream);
        sp.select(stream, d_k.as<KvQ4Group>(), d_q.as<float>(), pos, m);
        sp.attend(stream, d_k.as<KvQ4Group>(), d_v.as<KvQ4Group>(), d_q.as<float>(),
                  d_g.as<float>(), d_out.as<float>(), d_pm.as<float>(), d_pl.as<float>(),
                  d_po.as<float>(), pos, kv_end, m, false);
        hipLaunchKernelGGL(attention_splitk_reduce, dim3(kNumQHeads, m), kHeadDim, 0, stream,
                           d_pm.as<float>(), d_pl.as<float>(), d_po.as<float>(), d_g.as<float>(),
                           d_out.as<float>(), m, splits);
        HIP(hipStreamSynchronize(stream));
        std::vector<float> h(size_t(m) * kNumQHeads * kHeadDim);
        HIP(hipMemcpy(h.data(), d_out.ptr, h.size() * 4, hipMemcpyDeviceToHost));
        return h;
    };
    auto oa = run(qa), ob = run(qb);
    int differing = 0;
    const size_t row_elems = size_t(kNumQHeads) * kHeadDim;
    for (int r = 0; r < split; ++r)
        if (std::memcmp(oa.data() + r * row_elems, ob.data() + r * row_elems, row_elems * 4))
            ++differing;
    std::cout << "{\"check\":\"sparse_causal\",\"pos\":" << pos << ",\"m\":" << m
              << ",\"rows\":" << rows << ",\"split\":" << split << ",\"early_rows_changed\":" << differing << "}\n";
    if (expect_causal && differing)
        throw std::runtime_error("sparse selection is not causal: " + std::to_string(differing) +
                                 " early rows changed");
    return differing;
}

// M=1 Global Q4 decode. Time the pair and each stage independently.
template <int TK, int PU = 1>
std::vector<float> bench_inv_variant(const char *label, int pos, hipStream_t stream,
                                         const float *q, const KvQ4Group *k, const KvQ4Group *v,
                                         float *pm, float *pl, float *po, const float *gate,
                                         float *out, const int32_t *d_pos, int splits, int seg,
                                         const std::vector<float> &ref, double ref_p50) {
    auto partial = [&]() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(prefill_attention_fa2_s<KvQ4Group, TK, 128, PU, true>),
                           dim3(kNumKVHeads, 1, splits), 128, 0, stream, q, k, v,
                           static_cast<const float *>(nullptr), static_cast<float *>(nullptr), pm,
                           pl, po, 0, pos + 1, false, splits, 1, d_pos, seg);
    };
    auto reduce = [&]() {
        launch_attention_reduce(stream, select_attention_reducer(true, splits), pm, pl, po, gate,
                                out, 1, splits);
    };
    auto run = [&]() {
        partial();
        reduce();
    };
    run();
    HIP(hipGetLastError());
    std::vector<float> got(size_t(kNumQHeads) * kHeadDim);
    HIP(hipStreamSynchronize(stream));
    HIP(hipMemcpy(got.data(), out, got.size() * 4, hipMemcpyDeviceToHost));
    double p95 = 0;
    double p50 = measure_us(run, stream, p95);
    double unused = 0;
    double partial_us = measure_us(partial, stream, unused);
    double reduce_us = measure_us(reduce, stream, unused);
    hipFuncAttributes attr{};
    HIP(hipFuncGetAttributes(
        &attr, reinterpret_cast<const void *>(prefill_attention_fa2_s<KvQ4Group, TK, 128, PU, true>)));
    std::cout << std::fixed << std::setprecision(2) << "{\"bench\":\"decode_inv\",\"label\":\""
              << label << "\",\"pos\":" << pos << ",\"tile_k\":" << TK
              << ",\"pair_unroll\":" << PU << ",\"splits\":" << splits
              << ",\"partial_us\":" << partial_us << ",\"reduce_us\":" << reduce_us
              << ",\"active_splits\":" << pos / seg + 1
              << ",\"empty_workgroups\":" << (splits - pos / seg - 1) * kNumKVHeads
              << ",\"seg_keys\":" << seg << ",\"p50_us\":" << p50 << ",\"p95_us\":" << p95
              << ",\"speedup\":" << ref_p50 / p50 << ",\"rel_l2\":" << std::scientific
              << error(got, ref).rel_l2 << std::fixed << ",\"vgpr\":" << attr.numRegs
              << ",\"lds\":" << attr.sharedSizeBytes << ",\"spill\":" << attr.localSizeBytes
              << "}\n";
    return got;
}

void bench_decode(int pos, bool sweep = false) {
    Stream st;
    auto stream = st.handle;
    const int slots = pos + 2;
    uint32_t seed = 777u + uint32_t(pos);
    auto rand_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (float &x : v)
            x = rand_f32(seed);
        return v;
    };
    auto make_q4 = [&]() {
        auto x = rand_vec(size_t(slots) * kNumKVHeads * kHeadDim);
        std::vector<KvQ4Group> h(x.size() / kKvQ4GroupSize);
        for (size_t i = 0; i < h.size(); ++i)
            kv_q4_quantize_group(x.data() + i * kKvQ4GroupSize, h[i]);
        return h;
    };
    auto q = rand_vec(size_t(kNumQHeads) * kHeadDim);
    auto keys = make_q4(), vals = make_q4();
    std::vector<float> gate(kQkvgCols, 0.0f);
    Buffer d_q, d_k, d_v, d_g, d_pos, d_pm, d_pl, d_po, d_out;
    upload(d_q, q, stream);
    upload(d_k, keys, stream);
    upload(d_v, vals, stream);
    upload(d_g, gate, stream);
    int32_t p = pos;
    d_pos.allocate(4);
    HIP(hipMemcpy(d_pos.ptr, &p, 4, hipMemcpyHostToDevice));
    const size_t states = size_t(kNumQHeads) * 512;
    d_pm.allocate(states * 4);
    d_pl.allocate(states * 4);
    d_po.allocate(states * kHeadDim * 4);
    d_out.allocate(size_t(kNumQHeads) * kHeadDim * 4);

    // Reference: legacy shipped schedule.
    const int ref_splits = pos < 131072 ? 128 : (pos < 262144 ? 256 : 512);
    auto ref_run = [&]() {
        launch_wave_attention<KvQ4Group>(stream, d_q.as<float>(), d_k.as<KvQ4Group>(),
                                         d_v.as<KvQ4Group>(), d_pm.as<float>(), d_pl.as<float>(),
                                         d_po.as<float>(), pos, d_pos.as<int32_t>(), slots, false,
                                         ref_splits);
        launch_attention_reduce(stream, select_attention_reducer(true, ref_splits),
                                d_pm.as<float>(), d_pl.as<float>(), d_po.as<float>(),
                                d_g.as<float>(), d_out.as<float>(), 1, ref_splits);
    };
    ref_run();
    HIP(hipStreamSynchronize(stream));
    std::vector<float> ref(size_t(kNumQHeads) * kHeadDim);
    HIP(hipMemcpy(ref.data(), d_out.ptr, ref.size() * 4, hipMemcpyDeviceToHost));
    double p95 = 0;
    double ref_p50 = measure_us(ref_run, stream, p95);
    std::cout << std::fixed << std::setprecision(2) << "{\"bench\":\"decode_inv\",\"label\":\"wave_h2\""
              << ",\"pos\":" << pos << ",\"splits\":" << ref_splits << ",\"p50_us\":" << ref_p50
              << ",\"p95_us\":" << p95 << "}\n";

    if (sweep) {
        for (int shift : {7, 8, 9}) {
            auto full = adaptive_splits(pos, true, shift);
            auto compact = compact_inv_splits(pos, full);
            auto run = [&](const char *name, AttentionSplits grid) {
                return bench_inv_variant<kInvDecodeTileK, 8>(
                    name, pos, stream, d_q.as<float>(), d_k.as<KvQ4Group>(), d_v.as<KvQ4Group>(),
                    d_pm.as<float>(), d_pl.as<float>(), d_po.as<float>(), d_g.as<float>(),
                    d_out.as<float>(), d_pos.as<int32_t>(), grid.global, grid.global_seg, ref, ref_p50);
            };
            auto a = run("fa2_inv", full);
            if (compact != full) {
                auto b = run("fa2_compact", compact);
                if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)))
                    throw std::runtime_error("compact reduction differs from full grid");
            }
        }
        return;
    }
    const int splits = 1 << kBenchShift, seg = inv_segment_keys(pos, kBenchShift);
    auto go = [&]<int TK, int PU = 1>() {
        bench_inv_variant<TK, PU>("fa2_inv", pos, stream, d_q.as<float>(), d_k.as<KvQ4Group>(),
                              d_v.as<KvQ4Group>(), d_pm.as<float>(), d_pl.as<float>(),
                              d_po.as<float>(), d_g.as<float>(), d_out.as<float>(),
                              d_pos.as<int32_t>(), splits, seg, ref, ref_p50);
    };
    go.template operator()<16>();
    go.template operator()<16, 2>();
    go.template operator()<16, 4>();
    go.template operator()<16, 8>();
    go.template operator()<32>();
}

// DFlash verify (M rows): legacy wave_attention_verify against the fixed-segment kernel
// (TileQ=4) for several TileK. Times include the Split-K reduction.
template <int TK> void bench_verify_variant(int pos, int m, hipStream_t stream, const float *q,
                                            const KvQ4Group *k, const KvQ4Group *v, float *pm,
                                            float *pl, float *po, const float *gate, float *out,
                                            int splits, int seg, double ref_p50) {
    auto run = [&]() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(prefill_attention_fa2_s<KvQ4Group, TK, 512, 1, true>),
                           dim3(kNumKVHeads, (m + 3) / 4, splits), 512, 0, stream, q, k, v,
                           static_cast<const float *>(nullptr), static_cast<float *>(nullptr), pm,
                           pl, po, pos, pos + m, false, splits, m, static_cast<const int32_t *>(nullptr),
                           seg);
        hipLaunchKernelGGL(attention_splitk_reduce, dim3(kNumQHeads, m), kHeadDim, 0, stream, pm,
                           pl, po, gate, out, m, splits);
    };
    run();
    HIP(hipGetLastError());
    HIP(hipStreamSynchronize(stream));
    double p95 = 0;
    double p50 = measure_us(run, stream, p95);
    std::cout << std::fixed << std::setprecision(2) << "{\"bench\":\"verify_inv\",\"pos\":" << pos
              << ",\"m\":" << m << ",\"tile_k\":" << TK << ",\"splits\":" << splits
              << ",\"p50_us\":" << p50 << ",\"speedup\":" << ref_p50 / p50 << "}\n";
}

void bench_verify_schedule(int pos, int m) {
    Stream st;
    auto stream = st.handle;
    const int slots = pos + m;
    uint32_t seed = 991u + uint32_t(pos + m);
    auto rand_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (float &x : v)
            x = rand_f32(seed);
        return v;
    };
    auto make_q4 = [&]() {
        auto x = rand_vec(size_t(slots) * kNumKVHeads * kHeadDim);
        std::vector<KvQ4Group> h(x.size() / kKvQ4GroupSize);
        for (size_t i = 0; i < h.size(); ++i)
            kv_q4_quantize_group(x.data() + i * kKvQ4GroupSize, h[i]);
        return h;
    };
    auto q = rand_vec(size_t(m) * kNumQHeads * kHeadDim);
    auto keys = make_q4(), vals = make_q4();
    std::vector<float> gate(size_t(m) * kQkvgCols, 0.0f);
    Buffer d_q, d_k, d_v, d_g, d_pm, d_pl, d_po, d_out;
    upload(d_q, q, stream);
    upload(d_k, keys, stream);
    upload(d_v, vals, stream);
    upload(d_g, gate, stream);
    const size_t states = size_t(m) * kNumQHeads * 512;
    d_pm.allocate(states * 4);
    d_pl.allocate(states * 4);
    d_po.allocate(states * kHeadDim * 4);
    d_out.allocate(size_t(m) * kNumQHeads * kHeadDim * 4);
    const int ref_splits = pos < 131072 ? 128 : (pos < 262144 ? 256 : 512);
    auto ref_run = [&]() {
        launch_wave_attention_verify<KvQ4Group>(stream, d_q.as<float>(), d_k.as<KvQ4Group>(),
                                                d_v.as<KvQ4Group>(), d_pm.as<float>(),
                                                d_pl.as<float>(), d_po.as<float>(), pos, m, slots,
                                                false, ref_splits);
        hipLaunchKernelGGL(attention_splitk_reduce, dim3(kNumQHeads, m), kHeadDim, 0, stream,
                           d_pm.as<float>(), d_pl.as<float>(), d_po.as<float>(), d_g.as<float>(),
                           d_out.as<float>(), m, ref_splits);
    };
    ref_run();
    HIP(hipStreamSynchronize(stream));
    double p95 = 0;
    double ref_p50 = measure_us(ref_run, stream, p95);
    std::cout << std::fixed << std::setprecision(2) << "{\"bench\":\"verify_inv\",\"label\":\"wave_verify\",\"pos\":"
              << pos << ",\"m\":" << m << ",\"splits\":" << ref_splits << ",\"p50_us\":" << ref_p50
              << "}\n";
    const int splits = 1 << kBenchShift, seg = inv_segment_keys(pos, kBenchShift);
    auto go = [&]<int TK>() {
        bench_verify_variant<TK>(pos, m, stream, d_q.as<float>(), d_k.as<KvQ4Group>(),
                                 d_v.as<KvQ4Group>(), d_pm.as<float>(), d_pl.as<float>(),
                                 d_po.as<float>(), d_g.as<float>(), d_out.as<float>(), splits, seg,
                                 ref_p50);
    };
    go.template operator()<16>();
    go.template operator()<32>();
    go.template operator()<64>();
}
} // namespace

int main(int argc, char **argv) {
    try {
        require_mi50();
        if (argc == 2 && std::string(argv[1]) == "--check-long-reduce") {
            check_long_reduce();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--check-sparse") {
            for (int pos : {16384, 32768, 65536, 65601, 131072, 131136, 261632})
                check_sparse_select(pos, 4, false);
            check_sparse(4096, 512, 64, true);  // every block selected: sparse FA2 equals dense
            check_sparse(4096, 192, 64, true);
            check_sparse(60000, 512, 48, false);
            check_sparse(20000, 256, 24, false);
            for (int rows : {1, 2, 4}) {
                check_sparse(4096, 129, 64, true, rows);
                check_sparse(20001, 129, 256, false, rows);
                check_sparse_causal(20001, 129, 67, 96, true, rows);
            }
            for (int split : {256, 384})
                check_sparse_causal(60000, 512, split, 48, true);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--bench-sparse-select") {
            for (int pos : {32256, 65024, 130560, 261632})
                for (int rows : {1, 2, 4})
                    check_sparse_select(pos, rows, true);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--bench-schedules") {
            for (int pos : {32766, 32767, 32768, 40959, 40960, 65536, 131072, 262144, 524288, max_context - 2})
                bench_decode(pos, true);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--bench-decode") {
            for (int pos : {16384, 32768, 65536, 131072, 262144})
                bench_decode(pos);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--bench-verify-schedule") {
            for (int pos : {32768, 131072})
                for (int m : {4, 8, 16})
                    bench_verify_schedule(pos, m);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--check-invariant") {
            for (int shift : {7, 8, 9})
                for (int m : {1, 2, 3, 4, 5, 8, 16})
                    for (int pos : {16384, 20001, 32768, 40953, 49145, 131075, 262128 - 16})
                        check_invariant(pos, m, shift);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--bench-lds") {
            bench_fa2_q4_verify_and_prefill("boundary", 32768, 129, 17, false, true);
            bench_fa2_q4_verify_and_prefill("32k", 32256, 512, 16, false, true);
            bench_fa2_q4_verify_and_prefill("128k", 130560, 512, 64, false, true);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--bench-verify") {
            bench_fa2_q4_verify_and_prefill("q4_v_8k_m16", 8192, 16, 64, true);
            bench_fa2_q4_verify_and_prefill("q4_v_32k_m16", 32768, 16, 128, true);
            bench_fa2_q4_verify_and_prefill("q4_v_128k_m16", 131072, 16, 256, true);
            bench_fa2_q4_verify_and_prefill("q4_v_128k_m8", 131072, 8, 256, true);
            bench_fa2_q4_verify_and_prefill("q4_v_128k_m4", 131072, 4, 256, true);
            bench_fa2_q4_verify_and_prefill("q4_p_32k_m129", 32768, 129, 17, false);
            bench_fa2_q4_verify_and_prefill("q4_p_32k_m512", 32256, 512, 16, false);
            bench_fa2_q4_verify_and_prefill("q4_p_128k_m512", 131072, 512, 65, false);
            return 0;
        }
        check_prefill<__half>(0, 97, 1, true);
        check_prefill<__half>(4096, 1, 1, true);
        check_prefill<KvQ4Group>(8191, 1, 4, false);
        check_prefill<KvQ4Group>(131072, 1, 65, false);
        check_prefill<KvQ4Group>(32256, 512, 16, false);
        check_prefill<KvQ4Group>(32768, 128, 17, false);
        check_prefill<KvQ4Group>(32768, 129, 17, false);
        check_prefill<__half>(4103, 13, 3, true);
        check_prefill<KvQ4Group>(0, 9, 4, false);
        check_prefill<__half>(4500, 7, 1, true);
        check_prefill<__half>(4079, 128, 1, true);
        check_prefill<__half>(2047, 49, 2, false);
        check_prefill<KvQ4Group>(0, 512, 1, false);
        check_prefill<KvQ4Group>(0, 17, 1, false);
        check_prefill<KvQ4Group>(4096, 31, 3, false);
        check_prefill<KvQ4Group>(4096, 32, 3, false);
        // SWA ring boundary tests: pos=0, 2047, 2048, 2049, after 2 wraps (pos=4500), odd chunk m=7.
        verify_and_bench("swa_512_s8", true, 8192, 128, 512, 1, 8);
        verify_and_bench("swa_1024_s16", true, 8192, 128, 1024, 1, 16);
        verify_and_bench("swa_odd_ring_s16", true, 8192, 7, 2046, 1, 16);
        verify_and_bench("swa_odd_ring_s32", true, 8192, 7, 2062, 1, 32);
        verify_and_bench("swa_2048_s32", true, 8192, 128, 2048, 1, 32);
        verify_and_bench("swa_8192_s32", true, 16384, 128, 8192, 1, 32);
        verify_and_bench("swa_pos32_m1", true, 8192, 64, 32, 1, 4);
        verify_and_bench("swa_pos0_m1", true, 8192, 64, 0, 1, 1);
        verify_and_bench("swa_wrap_2047_m3", true, 8192, 64, 2047, 3, 1);
        verify_and_bench("swa_2wrap_4500_m1", true, 8192, 64, 4500, 1, 1);
        verify_and_bench("swa_2wrap_4500_m1_s32", true, 8192, 64, 4500, 1, 32);
        verify_and_bench("swa_chunk1_8192_m1_s32", true, 16384, 1, 8192, 1, 32);
        verify_and_bench("swa_2wrap_4500_m7", true, 8192, 64, 4500, 7, 1);
        // Global NoPE + split-K tests: short (512), medium (4096, splits=1 vs 4), long (16384, splits=8).
        verify_and_bench("global_512_s1", false, 32768, 64, 511, 1, 1);
        verify_and_bench("global_4096_s1", false, 32768, 64, 4095, 1, 1);
        verify_and_bench("global_4096_s4", false, 32768, 64, 4095, 1, 4);
        verify_and_bench("global_8193_s64", false, 32768, 64, 8192, 1, 64);
        verify_and_bench("global_16384_s1", false, 32768, 64, 16383, 1, 1);
        verify_and_bench("global_16384_s8", false, 32768, 64, 16383, 1, 8);
        // FlashAttention-2 prefill microbenchmarks & accuracy vs FP32 reference.
        bench_prefill_fa2<KvQ4Group>("fa2_q4_32k_m512_s16", 32256, 512, 16, false);
        bench_prefill_fa2<KvQ4Group>("fa2_q4_32k_m129_s17", 32768, 129, 17, false);
        bench_prefill_fa2<KvQ4Group>("fa2_q4_0_m17_s1", 0, 17, 1, false);
        bench_prefill_fa2<__half>("fa2_swa_4k_m512_s1", 4079, 512, 1, true);
        bench_prefill_fa2<__half>("fa2_swa_0_m97_s1", 0, 97, 1, true);
        bench_prefill_fa2<__half>("fa2_swa_4500_m128_s1", 4500, 128, 1, true);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
