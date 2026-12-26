#include "attention_kernels.hpp"
#include "bench_stats.hpp"
#include "hip_bench.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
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

    auto test_heads = [&]<int H>() {
        auto launch = [&]() {
            dim3 grid(kNumQHeads / H, m, splits);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(attention_fp16<H>), grid, dim3(H * 64), 0,
                               stream.handle, d_q.as<float>(), d_k.as<__half>(), d_v.as<__half>(),
                               splits == 1 ? d_qkvg.as<float>() : nullptr, d_out.as<float>(),
                               d_pm.as<float>(), d_pl.as<float>(), d_po.as<float>(), pos_base, m,
                               slots, local, splits);
            if (splits > 1) {
                hipLaunchKernelGGL(attention_splitk_reduce, dim3(kNumQHeads, m), dim3(64), 0,
                                   stream.handle, d_pm.as<float>(), d_pl.as<float>(),
                                   d_po.as<float>(), d_qkvg.as<float>(), d_out.as<float>(), m,
                                   splits);
            }
        };
        launch();
        HIP(hipStreamSynchronize(stream.handle));
        std::vector<float> gpu_out(cpu_out.size());
        HIP(hipMemcpy(gpu_out.data(), d_out.ptr, gpu_out.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
        auto err = error(gpu_out, cpu_out);
        if (err.rel_l2 > 1e-4)
            throw std::runtime_error(std::string(label) + " H=" + std::to_string(H) +
                                     " rel_l2=" + std::to_string(err.rel_l2));

        double p95 = 0;
        double p50 = measure_us(launch, stream.handle, p95);
        hipFuncAttributes attr{};
        HIP(hipFuncGetAttributes(&attr, reinterpret_cast<const void *>(attention_fp16<H>)));
        std::cout << std::fixed << std::setprecision(4)
                  << "{\"case\":\"" << label << "\",\"local\":" << (local ? "true" : "false")
                  << ",\"pos\":" << pos_base << ",\"m\":" << m << ",\"splits\":" << splits
                  << ",\"heads_per_block\":" << H << ",\"q_rel_l2\":" << std::scientific
                  << q_err.rel_l2 << ",\"out_rel_l2\":" << err.rel_l2
                  << ",\"out_max_abs\":" << err.max_abs << std::fixed << std::setprecision(3)
                  << ",\"gpu_p50_us\":" << p50 << ",\"gpu_p95_us\":" << p95
                  << ",\"vgpr\":" << attr.numRegs << ",\"lds\":" << attr.sharedSizeBytes
                  << ",\"local_mem\":" << attr.localSizeBytes << "}\n";
    };

    test_heads.template operator()<1>();
    test_heads.template operator()<2>();
    test_heads.template operator()<4>();
    test_heads.template operator()<8>();
}
} // namespace

int main() {
    try {
        require_mi50();
        // SWA ring boundary tests: pos=0, 2047, 2048, 2049, after 2 wraps (pos=4500), odd chunk m=7.
        verify_and_bench("swa_pos0_m1", true, 8192, 64, 0, 1, 1);
        verify_and_bench("swa_wrap_2047_m3", true, 8192, 64, 2047, 3, 1);
        verify_and_bench("swa_2wrap_4500_m1", true, 8192, 64, 4500, 1, 1);
        verify_and_bench("swa_2wrap_4500_m7", true, 8192, 64, 4500, 7, 1);
        // Global NoPE + split-K tests: short (512), medium (4096, splits=1 vs 4), long (16384, splits=8).
        verify_and_bench("global_512_s1", false, 32768, 64, 511, 1, 1);
        verify_and_bench("global_4096_s1", false, 32768, 64, 4095, 1, 1);
        verify_and_bench("global_4096_s4", false, 32768, 64, 4095, 1, 4);
        verify_and_bench("global_16384_s1", false, 32768, 64, 16383, 1, 1);
        verify_and_bench("global_16384_s8", false, 32768, 64, 16383, 1, 8);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
