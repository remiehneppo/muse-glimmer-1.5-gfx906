#include "bench_stats.hpp"
#include "hip_bench.hpp"
#include "prefill_attention.hpp"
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
    hipLaunchKernelGGL(qkv_norm_rope_kv_write, dim3(36, m), dim3(64), 0, stream.handle,
                       d_qkvg.as<float>(), d_q.as<float>(), d_k.as<__half>(), d_v.as<__half>(),
                       pos_base, m, slots, local);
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
                                   d_po.as<float>(), pos, slots, local, splits, m);
            },
            reinterpret_cast<const void *>(prefill_attention_fa2_s<KV, TK, BT>), &ref_out);
    };
    test_fixed.template operator()<2>();
    test_fa2_s.template operator()<32, 512>("fa2_t4_k32");
    test_fa2_s.template operator()<64, 512>("fa2_t4_k64");
}

void bench_fa2_q4_verify_and_prefill(const char *label, int pos, int m, int splits, bool is_verify) {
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
            if (!is_verify && std::memcmp(out.data(), ref->data(), out.size() * sizeof(float)))
                throw std::runtime_error(std::string(label) + " FA2 pair unroll changed output");
            auto e = error(out, *ref);
            rel = e.rel_l2;
            if (!(rel < 1e-3))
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
                                   false, splits);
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
                                   false, splits, m);
            },
            reinterpret_cast<const void *>(prefill_attention_fa2_s<KvQ4Group, 64, 512, 1>), nullptr,
            0.0);
        ref_out = std::move(r.first);
        ref_p50 = r.second;
    }

    auto test_sp = [&](int sp) {
        if (is_verify) {
            run_reduced(
                "fa2_t4_k32", sp,
                [&]() {
                    hipLaunchKernelGGL(HIP_KERNEL_NAME(prefill_attention_fa2_s<KvQ4Group, 32, 512>),
                                       dim3(kNumKVHeads, unsigned((m + 3) / 4), unsigned(sp)), 512,
                                       0, stream, d_q.as<float>(), d_k.as<KvQ4Group>(),
                                       d_v.as<KvQ4Group>(), d_g.as<float>(), d_out.as<float>(),
                                       d_pm.as<float>(), d_pl.as<float>(), d_po.as<float>(), pos,
                                       slots, false, sp, m);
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
                                   d_pl.as<float>(), d_po.as<float>(), pos, slots, false, sp, m);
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
} // namespace

int main(int argc, char **argv) {
    try {
        require_mi50();
        if (argc == 2 && std::string(argv[1]) == "--check-long-reduce") {
            check_long_reduce();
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
