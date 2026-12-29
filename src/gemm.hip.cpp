#include "bench_stats.hpp"
#include "dispatch_gemm.hpp"
#include "hip_bench.hpp"
#include "swiglu_a8.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace muse;

constexpr unsigned kWarmup = 6;
constexpr unsigned kRepeats = 40;
constexpr unsigned kGuard = 64;
constexpr uint32_t kGuardBits = 0x7f812345u; // signaling NaN pattern

uint32_t next_u32(uint32_t &s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

struct KernelMeta {
    const char *name;
    int regs;
    int shared;
    int local;
};

template <class Fn> KernelMeta inspect_kernel(const char *name, Fn fn) {
    hipFuncAttributes attr{};
    HIP(hipFuncGetAttributes(&attr, reinterpret_cast<const void *>(fn)));
    return KernelMeta{name, attr.numRegs, int(attr.sharedSizeBytes), int(attr.localSizeBytes)};
}

struct BenchShape {
    const char *op;
    unsigned n;
    unsigned k;
};

constexpr BenchShape kShapes[] = {
    {"qkvg", 8704, 6656},
    {"o", 6656, 4096},
    {"gate_up", 39936, 6656},
    {"down", 6656, 19968},
    {"head", 202048, 6656},
};

struct MultiTokenData {
    unsigned m, n, k;
    unsigned stride_a, stride_sums, stride_out;
    std::vector<uint32_t> codes;
    std::vector<Params> params;
    std::vector<int8_t> a;
    std::vector<int32_t> sums;
    std::vector<float> sx;
};

MultiTokenData make_synthetic(unsigned m, unsigned n, unsigned k, unsigned pad_a = 0,
                              unsigned pad_s = 0, unsigned pad_o = 0, uint32_t seed = 906) {
    MultiTokenData d{};
    d.m = m;
    d.n = n;
    d.k = k;
    unsigned groups = k / 256;
    d.stride_a = k + pad_a;
    d.stride_sums = groups + pad_s;
    d.stride_out = n + pad_o;

    uint32_t rng = seed ^ (n * 2654435761u) ^ (k * 40503u);
    d.codes.resize(size_t(n) * (k / 8));
    for (auto &w : d.codes)
        w = next_u32(rng);
    d.params.resize(size_t(n) * groups);
    for (size_t i = 0; i < d.params.size(); ++i) {
        float sc = (i % 2 == 0) ? 0.03125f : 0.0625f;
        float of = (i % 3 == 0) ? -7.5f : ((i % 3 == 1) ? -8.0f : -7.25f);
        d.params[i] = Params{_Float16(sc), _Float16(of)};
    }

    // Allocate +1 poisoned row beyond M to catch any OOB read when M is odd (e.g. M=15).
    d.a.assign(size_t(m + 1) * d.stride_a, -128);
    d.sums.assign(size_t(m + 1) * d.stride_sums, 0x3fffffff);
    d.sx.assign(m + 1, std::numeric_limits<float>::quiet_NaN());

    for (unsigned tok = 0; tok < m; ++tok) {
        int8_t *a_row = d.a.data() + size_t(tok) * d.stride_a;
        int32_t *s_row = d.sums.data() + size_t(tok) * d.stride_sums;
        if (tok % 4 == 0) {
            std::fill(a_row, a_row + k, int8_t(0));
            d.sx[tok] = 0x1p-24f;
        } else if (tok % 4 == 1) {
            for (unsigned i = 0; i < k; ++i)
                a_row[i] = (i & 1) ? int8_t(127) : int8_t(-127);
            d.sx[tok] = 3.5f;
        } else if (tok % 4 == 2) {
            std::fill(a_row, a_row + k, int8_t(-127));
            d.sx[tok] = 0.0625f;
        } else {
            for (unsigned i = 0; i < k; ++i)
                a_row[i] = int8_t(int(next_u32(rng) % 255u) - 127);
            d.sx[tok] = float(_Float16(0.02f * float(1 + (tok % 13))));
        }
        for (unsigned g = 0; g < groups; ++g) {
            int32_t acc = 0;
            for (unsigned i = 0; i < 256; ++i)
                acc += a_row[g * 256 + i];
            s_row[g] = acc;
        }
    }
    return d;
}

void verify_guards(const std::vector<float> &buf, unsigned m, unsigned n, unsigned stride_out) {
    for (unsigned i = 0; i < kGuard; ++i) {
        if (std::bit_cast<uint32_t>(buf[i]) != kGuardBits ||
            std::bit_cast<uint32_t>(buf[buf.size() - 1 - i]) != kGuardBits)
            throw std::runtime_error("guard band corrupted");
    }
    for (unsigned tok = 0; tok < m; ++tok) {
        for (unsigned col = n; col < stride_out; ++col) {
            float v = buf[kGuard + size_t(tok) * stride_out + col];
            if (std::bit_cast<uint32_t>(v) != kGuardBits)
                throw std::runtime_error("stride padding corrupted");
        }
    }
}

void verify_bit_exact(const std::vector<float> &ref, const std::vector<float> &got, unsigned m,
                      unsigned n, unsigned stride_out, const char *label) {
    for (unsigned tok = 0; tok < m; ++tok) {
        for (unsigned row = 0; row < n; ++row) {
            float r = ref[kGuard + size_t(tok) * stride_out + row];
            float g = got[kGuard + size_t(tok) * stride_out + row];
            if (!std::isfinite(g) || std::bit_cast<uint32_t>(r) != std::bit_cast<uint32_t>(g)) {
                throw std::runtime_error(std::string(label) + " mismatch at tok=" +
                                         std::to_string(tok) + " row=" + std::to_string(row) +
                                         " ref=" + std::to_string(r) + " got=" + std::to_string(g));
            }
        }
    }
}

template <class Launcher>
double measure_us(Launcher &&launch, hipStream_t stream, double &p95_us) {
    for (unsigned i = 0; i < kWarmup; ++i)
        launch();
    HIP(hipStreamSynchronize(stream));
    std::vector<double> samples;
    samples.reserve(kRepeats);
    Event start, stop;
    for (unsigned i = 0; i < kRepeats; ++i) {
        HIP(hipEventRecord(start.handle, stream));
        launch();
        HIP(hipEventRecord(stop.handle, stream));
        HIP(hipEventSynchronize(stop.handle));
        float ms = 0;
        HIP(hipEventElapsedTime(&ms, start.handle, stop.handle));
        samples.push_back(double(ms) * 1000.0);
    }
    auto t = timing(samples);
    p95_us = t.p95;
    return t.p50;
}

void run_grouped(const char *op, const MultiTokenData &d, const Buffer &d_codes,
                 const Buffer &d_params, const Buffer &d_a, const Buffer &d_sums,
                 const Buffer &d_sx, Buffer &d_out, hipStream_t stream, bool check_cpu) {
    const char *mode_name = "grouped";
    unsigned groups = d.k / 256;
    unsigned stride_a_words = d.stride_a / 4;
    size_t out_elems = size_t(d.m) * d.stride_out + 2 * kGuard;
    std::vector<float> guard_init(out_elems, std::bit_cast<float>(kGuardBits));
    std::vector<float> ref_host(out_elems), cand_host(out_elems);

    auto reset_out = [&]() {
        HIP(hipMemcpyAsync(d_out.ptr, guard_init.data(), out_elems * sizeof(float),
                           hipMemcpyHostToDevice, stream));
    };
    auto read_out = [&](std::vector<float> &dst) {
        HIP(hipMemcpyAsync(dst.data(), d_out.ptr, out_elems * sizeof(float),
                           hipMemcpyDeviceToHost, stream));
        HIP(hipStreamSynchronize(stream));
        verify_guards(dst, d.m, d.n, d.stride_out);
    };

    dim3 grid_ref((d.n + 3) / 4, d.m);
    auto launch_ref = [&]() {
        hipLaunchKernelGGL(gemm_ref, grid_ref, dim3(128), 0, stream, d_codes.as<uint32_t>(),
                           d_params.as<Params>(), d_a.as<uint32_t>(), stride_a_words,
                           d_sums.as<int32_t>(), d.stride_sums, d_sx.as<float>(), d.m, d.n, groups,
                           d_out.as<float>() + kGuard, d.stride_out);
    };

    reset_out();
    launch_ref();
    read_out(ref_host);

    if (check_cpu) {
        std::vector<float> cpu_out(size_t(d.m) * d.stride_out, std::bit_cast<float>(kGuardBits));
        emulate_gemm(d.m, d.n, d.k, d.codes.data(), d.params.data(), d.a.data(), d.stride_a,
                     d.sums.data(), d.stride_sums, d.sx.data(), cpu_out.data(), d.stride_out);
        for (unsigned tok = 0; tok < d.m; ++tok) {
            for (unsigned row = 0; row < d.n; ++row) {
                float c = cpu_out[size_t(tok) * d.stride_out + row];
                float g = ref_host[kGuard + size_t(tok) * d.stride_out + row];
                if (!std::isfinite(g) || std::fabs(c - g) > 1e-4f * (1.0f + std::fabs(c)))
                    throw std::runtime_error("gemm_ref vs CPU mismatch");
            }
        }
    }

    auto emit = [&](const KernelMeta &meta, double p50, double p95, double ref_p50) {
        double flops = 2.0 * double(d.m) * double(d.n) * double(d.k);
        double tops = flops / (p50 * 1e6);
        std::cout << std::fixed << std::setprecision(3)
                  << "{\"op\":\"" << op << "\",\"mode\":\"" << mode_name << "\",\"kernel\":\""
                  << meta.name << "\",\"m\":" << d.m << ",\"n\":" << d.n << ",\"k\":" << d.k
                  << ",\"gpu_p50_us\":" << p50 << ",\"gpu_p95_us\":" << p95
                  << ",\"us_per_tok\":" << (p50 / double(d.m))
                  << ",\"speedup_vs_ref\":" << (ref_p50 / p50) << ",\"tops\":" << tops
                  << ",\"vgpr\":" << meta.regs << ",\"lds\":" << meta.shared
                  << ",\"local\":" << meta.local << "}\n";
    };

    double ref_p95 = 0;
    double ref_p50 = measure_us(launch_ref, stream, ref_p95);
    emit(inspect_kernel("gemm_ref", gemm_ref), ref_p50, ref_p95, ref_p50);

    auto test_small = [&]<unsigned TileM, bool UseLds>(const char *kname) {
        if (d.m < 2)
            return;
        dim3 grid((d.n + 3) / 4, (d.m + TileM - 1) / TileM);
        auto launch = [&]() {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(small_m_gemm<TileM, UseLds>), grid, dim3(128), 0,
                               stream, d_codes.as<uint32_t>(), d_params.as<Params>(),
                               d_a.as<uint32_t>(), stride_a_words, d_sums.as<int32_t>(),
                               d.stride_sums, d_sx.as<float>(), d.m, d.n, groups,
                               d_out.as<float>() + kGuard, d.stride_out);
        };
        reset_out();
        launch();
        read_out(cand_host);
        verify_bit_exact(ref_host, cand_host, d.m, d.n, d.stride_out, kname);
        double p95 = 0;
        double p50 = measure_us(launch, stream, p95);
        emit(inspect_kernel(kname, small_m_gemm<TileM, UseLds>), p50, p95, ref_p50);
    };

    if (d.m <= 4) {
        test_small.template operator()<2, false>("small_m2_cache");
        test_small.template operator()<2, true>("small_m2_lds");
        test_small.template operator()<4, false>("small_m4_cache");
        test_small.template operator()<4, true>("small_m4_lds");
    } else if (d.m <= 8) {
        test_small.template operator()<8, false>("small_m8_cache");
        test_small.template operator()<8, true>("small_m8_lds");
    } else if (d.m <= 17) {
        test_small.template operator()<8, false>("small_m8_cache");
        test_small.template operator()<8, true>("small_m8_lds");
        test_small.template operator()<16, false>("small_m16_cache");
        test_small.template operator()<16, true>("small_m16_lds");
    }

    {
        auto test_prefill = [&]<unsigned TileM, unsigned TileN, unsigned RegM, unsigned RegN>(
                                const char *kname, unsigned min_m) {
            if (d.m < min_m)
                return;
            constexpr unsigned BlockThreads = (TileM / RegM) * (TileN / RegN);
            dim3 grid((d.n + TileN - 1) / TileN, (d.m + TileM - 1) / TileM);
            auto launch = [&]() {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_prefill<TileM, TileN, RegM, RegN>), grid,
                                   dim3(BlockThreads), 0, stream, d_codes.as<uint32_t>(),
                                   d_params.as<Params>(), d_a.as<uint32_t>(), stride_a_words,
                                   d_sums.as<int32_t>(), d.stride_sums, d_sx.as<float>(), d.m, d.n,
                                   groups, d_out.as<float>() + kGuard, d.stride_out);
            };
            reset_out();
            launch();
            read_out(cand_host);
            verify_bit_exact(ref_host, cand_host, d.m, d.n, d.stride_out, kname);
            double p95 = 0;
            double p50 = measure_us(launch, stream, p95);
            emit(inspect_kernel(kname, gemm_prefill<TileM, TileN, RegM, RegN>), p50, p95, ref_p50);
        };
        test_prefill.template operator()<8, 16, 1, 2>("prefill_8x16", 5);
        test_prefill.template operator()<8, 32, 2, 2>("prefill_8x32", 5);
        test_prefill.template operator()<8, 64, 2, 4>("prefill_8x64", 5);
        test_prefill.template operator()<16, 16, 2, 2>("prefill_16x16", 9);
        test_prefill.template operator()<16, 32, 2, 4>("prefill_16x32", 9);
        test_prefill.template operator()<16, 64, 4, 4>("prefill_16x64", 8);
        test_prefill.template operator()<32, 64, 4, 4>("prefill_32x64", 12);
        test_prefill.template operator()<64, 64, 4, 4>("prefill_64x64", 16);
        test_prefill.template operator()<128, 64, 8, 4>("prefill_128x64", 32);
        test_prefill.template operator()<64, 128, 4, 8>("prefill_64x128", 32);
    }
}

// Compare every deployed M path against the row-major reference, including
// the last partial batch during repacking. Start with a nonzero random row.
void check_interleaved(unsigned n, unsigned k) {
    Stream st;
    auto stream = st.handle;
    constexpr unsigned rows = 193;
    auto data = make_synthetic(rows + 3, n, k, 32, 3, 7);
    Buffer codes, params, a, sums, sx, out, temp;
    upload(codes, data.codes, stream);
    upload(params, data.params, stream);
    upload(a, data.a, stream);
    upload(sums, data.sums, stream);
    upload(sx, data.sx, stream);
    temp.allocate(kRepackBytes);
    const size_t count = rows * data.stride_out;
    std::vector<float> ref(count), got(count);
    out.allocate(count * sizeof(float));
    auto x = a.as<uint32_t>() + 3 * data.stride_a / 4;
    auto s = sums.as<int32_t>() + 3 * data.stride_sums;
    auto scale = sx.as<float>() + 3;
    hipLaunchKernelGGL(gemm_ref, dim3(n / 4, rows), 128, 0, stream, codes.as<uint32_t>(),
                       params.as<Params>(), x, data.stride_a / 4, s, data.stride_sums, scale, rows, n,
                       k / 256, out.as<float>(), data.stride_out);
    HIP(hipMemcpyAsync(ref.data(), out.ptr, count * sizeof(float), hipMemcpyDeviceToHost, stream));
    repack_projection(stream, codes.ptr, params.ptr, n, k, temp.ptr);
    auto check = [&](unsigned m, const uint32_t *input) {
        HIP(hipMemsetAsync(out.ptr, 0xff, count * sizeof(float), stream));
        launch_projection<kProjectionRows>(stream, codes.as<uint32_t>(), params.as<Params>(), input,
                                           data.stride_a / 4, s, data.stride_sums, scale, m, n, k,
                                           out.as<float>(), data.stride_out);
        HIP(hipMemcpyAsync(got.data(), out.ptr, count * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP(hipStreamSynchronize(stream));
        for (unsigned r = 0; r < rows; ++r) {
            size_t start = r * data.stride_out;
            if (r < m && std::memcmp(got.data() + start, ref.data() + start, n * sizeof(float)))
                throw std::runtime_error("interleaved projection mismatch m=" + std::to_string(m));
            for (unsigned j = r < m ? n : 0; j < data.stride_out; ++j)
                if (std::bit_cast<uint32_t>(got[start + j]) != 0xffffffffu)
                    throw std::runtime_error("interleaved projection overwrote padding");
        }
    };
    for (unsigned m : {1u,  2u,  3u,  4u,  5u,  8u,  9u,  15u, 16u, 17u, 18u, 19u, 31u, 32u,
                       33u, 63u, 64u, 65u, 66u, 67u, 68u, 69u, 73u, 81u, 82u, 96u, 97u,
                       127u, 128u, 129u, 160u, 161u, 192u, rows})
        check(m, x);
    // A single row, including a GEMV tail after a full tile, may have
    // only 16-byte alignment. Also exercise the unaligned fallback.
    HIP(hipMemcpyAsync(x - 4, data.a.data() + 3 * data.stride_a, rows * data.stride_a,
                       hipMemcpyHostToDevice, stream));
    for (unsigned m : {1u, 2u, 3u, 4u, 65u, 66u, 67u, 68u})
        check(m, x - 4);
    HIP(hipMemcpyAsync(x - 1, data.a.data() + 3 * data.stride_a, rows * data.stride_a,
                       hipMemcpyHostToDevice, stream));
    for (unsigned m : {1u, 2u, 4u, 5u, 15u, 31u, 64u, rows})
        check(m, x - 1);
}

void bench_repacked(unsigned n, unsigned k, unsigned m, bool metadata = false,
                    bool fusion = false, bool pipeline = false) {
    Stream st;
    auto stream = st.handle;
    auto data = make_synthetic(m, n, k, 0, 0, 0);
    if (fusion) {
        // Keep the synthetic post-SwiGLU scale representable in FP16.
        if (n != 39936 || k != 6656 || m == 0 || m % 64)
            throw std::invalid_argument("Gate/Up fusion requires full target tiles");
        for (unsigned t = 0; t < m; ++t)
            data.sx[t] = float(_Float16(std::max(0x1p-24f, data.sx[t] * 0x1p-12f)));
    }
    Buffer codes, params, a, sums, sx, out, temp;
    upload(codes, data.codes, stream);
    upload(params, data.params, stream);
    upload(a, data.a, stream);
    upload(sums, data.sums, stream);
    upload(sx, data.sx, stream);
    temp.allocate(kRepackBytes);
    const size_t count = size_t(m) * n;
    std::vector<float> ref(count), got(count);
    out.allocate(count * sizeof(float));
    unsigned groups = k / 256u;
    unsigned stride_a_words = data.stride_a / 4u;

    hipLaunchKernelGGL(gemm_ref, dim3(n / 4u, m), 128, 0, stream, codes.as<uint32_t>(),
                       params.as<Params>(), a.as<uint32_t>(), stride_a_words, sums.as<int32_t>(),
                       data.stride_sums, sx.as<float>(), m, n, groups, out.as<float>(), n);
    HIP(hipMemcpyAsync(ref.data(), out.ptr, count * sizeof(float), hipMemcpyDeviceToHost, stream));
    repack_projection(stream, codes.ptr, params.ptr, n, k, temp.ptr);
    HIP(hipStreamSynchronize(stream));

    if (fusion) {
        // Compare both pipelines with gemm_ref (before repack) + baseline SwiGLU.
        constexpr unsigned hidden = 19968;
        const size_t elements = size_t(m) * hidden;
        Buffer z, scale, quant, totals;
        z.allocate(elements * sizeof(float));
        scale.allocate(m * sizeof(float));
        quant.allocate(elements);
        totals.allocate(elements / 256 * sizeof(int32_t));
        auto finish = [&]<bool Fused>() {
            hipLaunchKernelGGL(batched_swiglu_a8<Fused>, dim3(m), 256, 0, stream,
                               Fused ? nullptr : out.as<float>(), m, hidden, z.as<float>(),
                               scale.as<float>(), quant.as<int8_t>(), totals.as<int32_t>());
        };
        auto snapshot = [&]() {
            std::vector<uint8_t> bytes((elements + m) * sizeof(float) + elements +
                                       elements / 256 * sizeof(int32_t));
            size_t offset = 0;
            auto copy = [&](Buffer &buffer, size_t len) {
                HIP(hipMemcpyAsync(bytes.data() + offset, buffer.ptr, len, hipMemcpyDeviceToHost,
                                   stream));
                offset += len;
            };
            copy(z, elements * sizeof(float));
            copy(scale, m * sizeof(float));
            copy(quant, elements);
            copy(totals, elements / 256 * sizeof(int32_t));
            HIP(hipStreamSynchronize(stream));
            return bytes;
        };
        finish.template operator()<false>();
        const auto expected = snapshot();
        auto bench = [&]<bool Fused>() {
            auto launch = [&] {
                if constexpr (Fused)
                    launch_gate_swiglu(stream, codes.as<uint32_t>(), params.as<Params>(),
                                       a.as<uint32_t>(), sums.as<int32_t>(), sx.as<float>(), m,
                                       z.as<float>());
                else
                    launch_projection<kProjectionRows>(
                        stream, codes.as<uint32_t>(), params.as<Params>(), a.as<uint32_t>(),
                        stride_a_words, sums.as<int32_t>(), data.stride_sums, sx.as<float>(),
                        m, n, k, out.as<float>(), n);
                finish.template operator()<Fused>();
            };
            HIP(hipMemsetAsync(out.ptr, 0xff, count * sizeof(float), stream));
            HIP(hipMemsetAsync(z.ptr, 0xff, elements * sizeof(float), stream));
            HIP(hipMemsetAsync(scale.ptr, 0xff, m * sizeof(float), stream));
            HIP(hipMemsetAsync(quant.ptr, 0x80, elements, stream));
            HIP(hipMemsetAsync(totals.ptr, 0x80, elements / 256 * sizeof(int32_t), stream));
            launch();
            HIP(hipGetLastError());
            if (snapshot() != expected)
                throw std::runtime_error("Gate/Up epilogue mismatch vs gemm_ref");
            double p95 = 0;
            double p50 = measure_us(launch, stream, p95);
            auto meta = inspect_kernel("gate", gemm_prefill<64, 64, 4, 4, kProjectionRows,
                                       true, true, true, false, false, Fused>);
            std::cout << "{\"m\":" << m << ",\"fused\":" << (Fused ? "true" : "false")
                      << ",\"exact\":true,\"p50_us\":" << p50 << ",\"p95_us\":" << p95
                      << ",\"vgpr\":" << meta.regs << "}\n";
        };
        bench.template operator()<false>();
        bench.template operator()<true>();
        return;
    }

    double base_p50 = 0.0;
    auto test = [&](const char *label, auto &&launch, const void *fn) {
        HIP(hipMemsetAsync(out.ptr, 0xff, count * sizeof(float), stream));
        launch();
        HIP(hipGetLastError());
        HIP(hipMemcpyAsync(got.data(), out.ptr, count * sizeof(float), hipMemcpyDeviceToHost,
                           stream));
        HIP(hipStreamSynchronize(stream));
        if (std::memcmp(got.data(), ref.data(), count * sizeof(float)) != 0)
            throw std::runtime_error(std::string(label) + " mismatch n=" + std::to_string(n) +
                                     " k=" + std::to_string(k) + " m=" + std::to_string(m));
        double p95 = 0.0;
        double p50 = measure_us(launch, stream, p95);
        if (base_p50 == 0.0)
            base_p50 = p50;
        hipFuncAttributes attr{};
        HIP(hipFuncGetAttributes(&attr, fn));
        std::cout << std::fixed << std::setprecision(2) << "{\"n\":" << n << ",\"k\":" << k
                  << ",\"m\":" << m << ",\"kernel\":\"" << label << "\",\"p50_us\":" << p50
                  << ",\"p95_us\":" << p95 << ",\"speedup\":" << (base_p50 / p50)
                  << ",\"vgpr\":" << attr.numRegs << ",\"lds\":" << attr.sharedSizeBytes
                  << ",\"local\":" << attr.localSizeBytes << "}\n";
    };

    if (m >= 64) {
        // Benchmark the same aligned, repacked path and grid as the engine.
        test("engine_64x64", [&]() {
            launch_projection<kProjectionRows>(stream, codes.as<uint32_t>(), params.as<Params>(),
                                               a.as<uint32_t>(), stride_a_words, sums.as<int32_t>(),
                                               data.stride_sums, sx.as<float>(), m, n, k,
                                               out.as<float>(), n);
        }, reinterpret_cast<const void *>(
               gemm_prefill<64, 64, 4, 4, kProjectionRows, true, true, true>));
        auto register_tile = [&]<unsigned RM, unsigned RN, bool Early = false, bool Share = false,
                                 bool Next = false, unsigned Blocks = 3>(
                                 const char *name) {
            auto kernel = gemm_prefill<64, 64, RM, RN, kProjectionRows, true, true, true, Early, Share,
                                       false, Next, Blocks>;
            test(name, [&]() {
                hipLaunchKernelGGL(kernel, dim3(m / 64, n / 64), (64 / RM) * (64 / RN), 0, stream,
                                   codes.as<uint32_t>(), params.as<Params>(), a.as<uint32_t>(),
                                   stride_a_words, sums.as<int32_t>(), data.stride_sums,
                                   sx.as<float>(), m, n, groups, out.as<float>(), n);
            }, reinterpret_cast<const void *>(kernel));
        };
        if (pipeline) {
            register_tile.template operator()<4, 4, false, false, true, 2>("next_group");
            register_tile.template operator()<4, 4, false, false, false, 2>("two_blocks");
            return;
        }
        if (metadata) {
            register_tile.template operator()<4, 4, true>("early_params");
            register_tile.template operator()<4, 4, false, true>("share_sums");
            return;
        }
        register_tile.template operator()<4, 8>("aligned_64x64_r4x8");
        register_tile.template operator()<8, 4>("aligned_64x64_r8x4");
        test("aligned_32x64", [&]() {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(gemm_prefill<32, 64, 4, 4, kProjectionRows, true, true, false>),
                dim3(n / 64, m / 32), 128, 0, stream, codes.as<uint32_t>(), params.as<Params>(),
                a.as<uint32_t>(), stride_a_words, sums.as<int32_t>(), data.stride_sums,
                sx.as<float>(), m, n, groups, out.as<float>(), n);
        }, reinterpret_cast<const void *>(
               gemm_prefill<32, 64, 4, 4, kProjectionRows, true, true, false>));
        return;
    }

    if (m == 16) {
        test(
            "splitg2_2bar_pf",
            [&]() {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(gemm_splitg_smallm<16, 32, 2, 4, 2, 3, 2, true,
                                                       SplitGLinearStore, false>),
                    dim3(n / 32u), dim3(128), 0, stream, codes.as<uint32_t>(), params.as<Params>(),
                    a.as<uint32_t>(), stride_a_words, sums.as<int32_t>(), data.stride_sums,
                    sx.as<float>(), m, n, groups, out.as<float>(), n);
            },
            reinterpret_cast<const void *>(
                gemm_splitg_smallm<16, 32, 2, 4, 2, 3, 2, true, SplitGLinearStore, false>));
        test(
            "splitg2_2bar_npf",
            [&]() {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(gemm_splitg_smallm<16, 32, 2, 4, 2, 3, 4, false,
                                                       SplitGLinearStore, false>),
                    dim3(n / 32u), dim3(128), 0, stream, codes.as<uint32_t>(), params.as<Params>(),
                    a.as<uint32_t>(), stride_a_words, sums.as<int32_t>(), data.stride_sums,
                    sx.as<float>(), m, n, groups, out.as<float>(), n);
            },
            reinterpret_cast<const void *>(
                gemm_splitg_smallm<16, 32, 2, 4, 2, 3, 4, false, SplitGLinearStore, false>));
        test(
            "splitg2_1bar_pf",
            [&]() {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(gemm_splitg_smallm<16, 32, 2, 4, 2, 3, 2, true,
                                                       SplitGLinearStore, true>),
                    dim3(n / 32u), dim3(128), 0, stream, codes.as<uint32_t>(), params.as<Params>(),
                    a.as<uint32_t>(), stride_a_words, sums.as<int32_t>(), data.stride_sums,
                    sx.as<float>(), m, n, groups, out.as<float>(), n);
            },
            reinterpret_cast<const void *>(
                gemm_splitg_smallm<16, 32, 2, 4, 2, 3, 2, true, SplitGLinearStore, true>));
        test(
            "splitg2_1bar_npf",
            [&]() {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(gemm_splitg_smallm<16, 32, 2, 4, 2, 3, 4, false,
                                                       SplitGLinearStore, true>),
                    dim3(n / 32u), dim3(128), 0, stream, codes.as<uint32_t>(), params.as<Params>(),
                    a.as<uint32_t>(), stride_a_words, sums.as<int32_t>(), data.stride_sums,
                    sx.as<float>(), m, n, groups, out.as<float>(), n);
            },
            reinterpret_cast<const void *>(
                gemm_splitg_smallm<16, 32, 2, 4, 2, 3, 4, false, SplitGLinearStore, true>));
    } else if (m == 8) {
        test(
            "splitg4_2bar_pf",
            [&]() {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(gemm_splitg_smallm<8, 32, 1, 4, 4, 2, 4, true,
                                                       SplitGLinearStore, false>),
                    dim3(n / 32u), dim3(256), 0, stream, codes.as<uint32_t>(), params.as<Params>(),
                    a.as<uint32_t>(), stride_a_words, sums.as<int32_t>(), data.stride_sums,
                    sx.as<float>(), m, n, groups, out.as<float>(), n);
            },
            reinterpret_cast<const void *>(
                gemm_splitg_smallm<8, 32, 1, 4, 4, 2, 4, true, SplitGLinearStore, false>));
        test(
            "splitg4_1bar_pf",
            [&]() {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(gemm_splitg_smallm<8, 32, 1, 4, 4, 2, 4, true,
                                                       SplitGLinearStore, true>),
                    dim3(n / 32u), dim3(256), 0, stream, codes.as<uint32_t>(), params.as<Params>(),
                    a.as<uint32_t>(), stride_a_words, sums.as<int32_t>(), data.stride_sums,
                    sx.as<float>(), m, n, groups, out.as<float>(), n);
            },
            reinterpret_cast<const void *>(
                gemm_splitg_smallm<8, 32, 1, 4, 4, 2, 4, true, SplitGLinearStore, true>));
        test(
            "splitg4_2bar_npf",
            [&]() {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(gemm_splitg_smallm<8, 32, 1, 4, 4, 2, 4, false,
                                                       SplitGLinearStore, false>),
                    dim3(n / 32u), dim3(256), 0, stream, codes.as<uint32_t>(), params.as<Params>(),
                    a.as<uint32_t>(), stride_a_words, sums.as<int32_t>(), data.stride_sums,
                    sx.as<float>(), m, n, groups, out.as<float>(), n);
            },
            reinterpret_cast<const void *>(
                gemm_splitg_smallm<8, 32, 1, 4, 4, 2, 4, false, SplitGLinearStore, false>));
        test(
            "splitg4_1bar_npf",
            [&]() {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(gemm_splitg_smallm<8, 32, 1, 4, 4, 2, 4, false,
                                                       SplitGLinearStore, true>),
                    dim3(n / 32u), dim3(256), 0, stream, codes.as<uint32_t>(), params.as<Params>(),
                    a.as<uint32_t>(), stride_a_words, sums.as<int32_t>(), data.stride_sums,
                    sx.as<float>(), m, n, groups, out.as<float>(), n);
            },
            reinterpret_cast<const void *>(
                gemm_splitg_smallm<8, 32, 1, 4, 4, 2, 4, false, SplitGLinearStore, true>));
    } else if (m == 4) {
        test(
            "splitg4_2bar_pf",
            [&]() {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(gemm_splitg_smallm<4, 32, 1, 2, 4, 2, 4, true,
                                                       SplitGLinearStore, false>),
                    dim3(n / 32u), dim3(256), 0, stream, codes.as<uint32_t>(), params.as<Params>(),
                    a.as<uint32_t>(), stride_a_words, sums.as<int32_t>(), data.stride_sums,
                    sx.as<float>(), m, n, groups, out.as<float>(), n);
            },
            reinterpret_cast<const void *>(
                gemm_splitg_smallm<4, 32, 1, 2, 4, 2, 4, true, SplitGLinearStore, false>));
        test(
            "splitg4_1bar_pf",
            [&]() {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(gemm_splitg_smallm<4, 32, 1, 2, 4, 2, 4, true,
                                                       SplitGLinearStore, true>),
                    dim3(n / 32u), dim3(256), 0, stream, codes.as<uint32_t>(), params.as<Params>(),
                    a.as<uint32_t>(), stride_a_words, sums.as<int32_t>(), data.stride_sums,
                    sx.as<float>(), m, n, groups, out.as<float>(), n);
            },
            reinterpret_cast<const void *>(
                gemm_splitg_smallm<4, 32, 1, 2, 4, 2, 4, true, SplitGLinearStore, true>));
    }
}

void run_shape(const char *op, unsigned n, unsigned k, const std::vector<unsigned> &ms,
               unsigned pad_a, unsigned pad_s, unsigned pad_o, bool check_cpu) {
    Stream stream;
    unsigned max_m = *std::max_element(ms.begin(), ms.end());
    auto base = make_synthetic(max_m, n, k, pad_a, pad_s, pad_o);
    Buffer d_codes, d_params, d_a, d_sums, d_sx, d_out;
    upload(d_codes, base.codes, stream.handle);
    upload(d_params, base.params, stream.handle);
    upload(d_a, base.a, stream.handle);
    upload(d_sums, base.sums, stream.handle);
    upload(d_sx, base.sx, stream.handle);
    d_out.allocate((size_t(max_m) * base.stride_out + 2 * kGuard) * sizeof(float));

    for (unsigned m : ms) {
        MultiTokenData view = base;
        view.m = m;
        // Upload valid rows 0..m-1 and poison row m on device so odd M (e.g. 15) proves no OOB read.
        HIP(hipMemcpyAsync(d_a.ptr, base.a.data(), size_t(m) * base.stride_a,
                           hipMemcpyHostToDevice, stream.handle));
        HIP(hipMemcpyAsync(d_sums.ptr, base.sums.data(),
                           size_t(m) * base.stride_sums * sizeof(int32_t), hipMemcpyHostToDevice,
                           stream.handle));
        HIP(hipMemcpyAsync(d_sx.ptr, base.sx.data(), size_t(m) * sizeof(float),
                           hipMemcpyHostToDevice, stream.handle));
        std::vector<int8_t> poison_a(base.stride_a, -128);
        std::vector<int32_t> poison_s(base.stride_sums, 0x3fffffff);
        float poison_sx = std::numeric_limits<float>::quiet_NaN();
        HIP(hipMemcpyAsync(d_a.as<int8_t>() + size_t(m) * base.stride_a, poison_a.data(),
                           poison_a.size(), hipMemcpyHostToDevice, stream.handle));
        HIP(hipMemcpyAsync(d_sums.as<int32_t>() + size_t(m) * base.stride_sums, poison_s.data(),
                           poison_s.size() * sizeof(int32_t), hipMemcpyHostToDevice,
                           stream.handle));
        HIP(hipMemcpyAsync(d_sx.as<float>() + m, &poison_sx, sizeof(float), hipMemcpyHostToDevice,
                           stream.handle));

        run_grouped(op, view, d_codes, d_params, d_a, d_sums, d_sx, d_out, stream.handle,
                    check_cpu);
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        require_mi50();
        if (argc == 2 && std::string(argv[1]) == "--check-interleaved") {
            for (auto shape : kShapes)
                if (shape.n != 202048)
                    check_interleaved(shape.n, shape.k);
            std::cout << "{\"interleaved_exact\":true}\n";
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--bench-gate-fusion") {
            for (unsigned m : {64u, 128u, 512u})
                bench_repacked(39936, 6656, m, false, true);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--bench-pipeline") {
            for (unsigned m : {64u, 128u, 256u, 512u})
                for (auto shape : kShapes)
                    if (shape.n == 39936 || shape.k == 19968)
                        bench_repacked(shape.n, shape.k, m, false, false, true);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--bench-metadata") {
            for (unsigned m : {128u, 512u})
                for (auto shape : kShapes)
                    if (shape.n == 39936 || shape.k == 19968)
                        bench_repacked(shape.n, shape.k, m, true);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--bench-interleaved") {
            for (unsigned m : {128u, 256u, 512u, 1024u})
                for (auto shape : kShapes)
                    if (shape.n != vocab)
                        bench_repacked(shape.n, shape.k, m);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--bench-smallm") {
            for (unsigned m : {4u, 8u, 16u})
                for (auto shape : kShapes)
                    if (shape.n != 202048)
                        bench_repacked(shape.n, shape.k, m);
            return 0;
        }
        bool full = (argc > 1 && std::string(argv[1]) == "--full");
        // First: edge-case correctness check with non-default strides + odd N + odd M vs CPU.
        run_shape("edge_stride", 19, 512, {1, 2, 15, 16, 17}, 32, 3, 7, true);
        std::vector<unsigned> ms = full
                                       ? std::vector<unsigned>{1, 2, 4, 8, 12, 15, 16, 17, 32, 64, 128}
                                       : std::vector<unsigned>{1, 2, 4, 8, 15, 16, 17};
        for (const auto &s : kShapes)
            run_shape(s.op, s.n, s.k, ms, 0, 0, 0, false);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
