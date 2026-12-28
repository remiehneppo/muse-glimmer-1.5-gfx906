#include "bench_stats.hpp"
#include "device.hpp"
#include "hip_bench.hpp"
#include "w4a16_kernels.hpp"
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {
using namespace muse;

struct W4Shape {
    const char *name;
    unsigned n;
    unsigned k;
};
} // namespace

int main() {
    try {
        require_mi50();
        Stream stream;
        Event ev0, ev1;
        std::mt19937 rng(906);
        std::uniform_int_distribution<uint32_t> u32_dist(0, UINT32_MAX);
        std::normal_distribution<float> f_dist(0.0f, 1.0f);

        const std::vector<W4Shape> shapes{
            {"fc", 6656, 33280},
            {"q_proj", 4096, 6656},
            {"k_proj", 1024, 6656},
            {"o_proj", 6656, 4096},
            {"gate_up", 39936, 6656},
            {"down_proj", 6656, 19968},
            {"lm_head", 202048, 6656},
        };

        // Parity against CPU BF16 reference on full K sizes across M = 1, 8, 15, 16
        for (const auto &sh : shapes) {
            unsigned test_n = std::min(sh.n, 64u);
            unsigned groups = sh.k / 256;
            std::vector<uint32_t> h_codes(size_t(test_n) * groups * 32);
            std::vector<Params> h_params(size_t(test_n) * groups);
            for (auto &w : h_codes)
                w = u32_dist(rng);
            for (auto &p : h_params) {
                p.scale = _Float16(std::fabs(f_dist(rng)) * 0.04f + 0.004f);
                p.offset = _Float16(f_dist(rng) * 1.5f);
            }
            Buffer d_codes, d_params, d_x, d_out;
            upload(d_codes, h_codes, stream.handle);
            upload(d_params, h_params, stream.handle);

            for (unsigned m : {1u, 8u, 15u, 16u}) {
                std::vector<uint16_t> h_x(size_t(m) * sh.k);
                for (auto &v : h_x)
                    v = host_f32_to_bf16_rtne(f_dist(rng));
                upload(d_x, h_x, stream.handle);
                d_out.allocate(size_t(m) * test_n * sizeof(float));
                launch_w4a16_projection<false>(stream.handle, d_codes.as<uint32_t>(),
                                               d_params.as<Params>(), d_x.as<uint16_t>(), sh.k, m,
                                               test_n, sh.k, d_out.as<float>(), test_n);
                std::vector<float> h_gpu(size_t(m) * test_n);
                HIP(hipMemcpyAsync(h_gpu.data(), d_out.ptr, h_gpu.size() * sizeof(float),
                                   hipMemcpyDeviceToHost, stream.handle));
                HIP(hipStreamSynchronize(stream.handle));

                auto h_cpu = w4a16_project_cpu(h_codes.data(), h_params.data(), h_x.data(), sh.k,
                                               m, test_n, sh.k, false);
                auto err = error(h_gpu, h_cpu);
                if (err.rel_l2 >= 1e-5)
                    throw std::runtime_error(std::string("W4A16 mismatch on ") + sh.name +
                                             " m=" + std::to_string(m));
            }
        }

        // Parity check for repacked (Rows = kProjectionRows) W4A16 SplitG fdot2 path
        for (const auto &sh : shapes) {
            unsigned test_n = 128u;
            unsigned groups = sh.k / 256;
            std::vector<uint32_t> h_codes(size_t(test_n) * groups * 32);
            std::vector<Params> h_params(size_t(test_n) * groups);
            for (auto &w : h_codes)
                w = u32_dist(rng);
            for (auto &p : h_params) {
                p.scale = _Float16(std::fabs(f_dist(rng)) * 0.04f + 0.004f);
                p.offset = _Float16(f_dist(rng) * 1.5f);
            }
            Buffer d_codes, d_params, d_scratch, d_x, d_out;
            upload(d_codes, h_codes, stream.handle);
            upload(d_params, h_params, stream.handle);
            d_scratch.allocate(16u * 1024u * 1024u);
            HIP(repack_w4a16_projection(stream.handle, d_codes.as<uint32_t>(),
                                        d_params.as<Params>(), test_n, sh.k, d_scratch.ptr,
                                        16u * 1024u * 1024u));

            for (unsigned m : {1u, 4u, 7u, 8u, 15u, 16u}) {
                std::vector<uint16_t> h_x(size_t(m) * sh.k);
                for (auto &v : h_x)
                    v = host_f32_to_bf16_rtne(f_dist(rng));
                upload(d_x, h_x, stream.handle);
                d_out.allocate(size_t(m) * test_n * sizeof(float));
                launch_w4a16_projection<false, kProjectionRows>(
                    stream.handle, d_codes.as<uint32_t>(), d_params.as<Params>(),
                    d_x.as<uint16_t>(), sh.k, m, test_n, sh.k, d_out.as<float>(), test_n);
                std::vector<float> h_gpu(size_t(m) * test_n);
                HIP(hipMemcpyAsync(h_gpu.data(), d_out.ptr, h_gpu.size() * sizeof(float),
                                   hipMemcpyDeviceToHost, stream.handle));
                HIP(hipStreamSynchronize(stream.handle));

                auto h_cpu = w4a16_project_cpu(h_codes.data(), h_params.data(), h_x.data(), sh.k,
                                               m, test_n, sh.k, false);
                auto err = error(h_gpu, h_cpu);
                if (err.rel_l2 >= 1e-5)
                    throw std::runtime_error(std::string("W4A16 repacked mismatch on ") + sh.name +
                                             " m=" + std::to_string(m) +
                                             " rel_l2=" + std::to_string(err.rel_l2));
            }
        }

        // Benchmark real assistant dimensions at M = 16 (lm_head at M = 15) and M = 8 (lm_head at M = 7)
        for (unsigned base_m : {16u, 8u}) {
        for (const auto &sh : shapes) {
            unsigned m = (std::string(sh.name) == "lm_head") ? (base_m - 1u) : base_m;
            unsigned groups = sh.k / 256;
            size_t code_words = size_t(sh.n) * groups * 32;
            std::vector<uint32_t> h_codes(code_words, 0x12345678u);
            std::vector<Params> h_params(size_t(sh.n) * groups);
            for (auto &p : h_params) {
                p.scale = _Float16(0.01f);
                p.offset = _Float16(-7.5f);
            }
            std::vector<uint16_t> h_x(size_t(m) * sh.k, host_f32_to_bf16_rtne(0.25f));
            Buffer d_codes, d_params, d_x, d_out;
            upload(d_codes, h_codes, stream.handle);
            upload(d_params, h_params, stream.handle);
            upload(d_x, h_x, stream.handle);
            d_out.allocate(size_t(m) * sh.n * sizeof(uint16_t));

            for (int w = 0; w < 5; ++w)
                launch_w4a16_projection<true>(stream.handle, d_codes.as<uint32_t>(),
                                              d_params.as<Params>(), d_x.as<uint16_t>(), sh.k, m,
                                              sh.n, sh.k, d_out.as<uint16_t>(), sh.n);
            HIP(hipStreamSynchronize(stream.handle));

            std::vector<double> us;
            for (int r = 0; r < 30; ++r) {
                HIP(hipEventRecord(ev0.handle, stream.handle));
                launch_w4a16_projection<true>(stream.handle, d_codes.as<uint32_t>(),
                                              d_params.as<Params>(), d_x.as<uint16_t>(), sh.k, m,
                                              sh.n, sh.k, d_out.as<uint16_t>(), sh.n);
                HIP(hipEventRecord(ev1.handle, stream.handle));
                HIP(hipEventSynchronize(ev1.handle));
                float ms = 0.0f;
                HIP(hipEventElapsedTime(&ms, ev0.handle, ev1.handle));
                us.push_back(double(ms) * 1000.0);
            }
            auto st = timing(us);
            double bytes = double(code_words) * 4.0 + double(h_params.size()) * 4.0 +
                           double(m) * sh.k * 2.0 + double(m) * sh.n * 2.0;
            double gbps = bytes / (st.p50 * 1e3);
            double tflops = (2.0 * double(m) * sh.n * sh.k) / (st.p50 * 1e6);
            std::cout << std::fixed << std::setprecision(2)
                      << "{\"op\":\"" << sh.name << "\",\"m\":" << m << ",\"n\":" << sh.n
                      << ",\"k\":" << sh.k << ",\"parity_rel_l2_ok\":true"
                      << ",\"p50_us\":" << st.p50 << ",\"p95_us\":" << st.p95
                      << ",\"gb_s\":" << gbps << ",\"tflops\":" << tflops << "}\n";
        }
        }

        // Parity + benchmark for BF16 linear projections (conv kernel_projection & selector hidden_projection)
        const std::vector<W4Shape> bf16_shapes{
            {"conv_proj_bf16", 1664, 6656},
            {"sel_proj_bf16", 256, 6656},
        };
        for (const auto &sh : bf16_shapes) {
            unsigned m = (std::string(sh.name) == "sel_proj_bf16") ? 15u : 16u;
            unsigned test_n = std::min(sh.n, 64u);
            std::vector<uint16_t> h_w(size_t(sh.n) * sh.k);
            for (size_t i = 0; i < h_w.size(); ++i)
                h_w[i] = host_f32_to_bf16_rtne(f_dist(rng) * 0.25f);
            Buffer d_w, d_x, d_out;
            upload(d_w, h_w, stream.handle);
            for (unsigned pm : {1u, 8u, 15u, 16u}) {
                std::vector<uint16_t> h_x(size_t(pm) * sh.k);
                for (auto &v : h_x)
                    v = host_f32_to_bf16_rtne(f_dist(rng));
                upload(d_x, h_x, stream.handle);
                d_out.allocate(size_t(pm) * test_n * sizeof(float));
                launch_bf16_linear<false>(stream.handle, d_w.as<uint16_t>(), d_x.as<uint16_t>(),
                                          sh.k, pm, test_n, sh.k, d_out.as<float>(), test_n);
                std::vector<float> h_gpu(size_t(pm) * test_n);
                HIP(hipMemcpyAsync(h_gpu.data(), d_out.ptr, h_gpu.size() * sizeof(float),
                                   hipMemcpyDeviceToHost, stream.handle));
                HIP(hipStreamSynchronize(stream.handle));
                auto h_cpu =
                    bf16_linear_cpu(h_w.data(), h_x.data(), sh.k, pm, test_n, sh.k, false);
                auto err = error(h_gpu, h_cpu);
                if (err.rel_l2 >= 1e-5)
                    throw std::runtime_error(std::string("BF16 linear mismatch on ") + sh.name);
            }

            std::vector<uint16_t> h_x(size_t(m) * sh.k, host_f32_to_bf16_rtne(0.25f));
            upload(d_x, h_x, stream.handle);
            d_out.allocate(size_t(m) * sh.n * sizeof(uint16_t));
            for (int w = 0; w < 5; ++w)
                launch_bf16_linear<true>(stream.handle, d_w.as<uint16_t>(), d_x.as<uint16_t>(),
                                         sh.k, m, sh.n, sh.k, d_out.as<uint16_t>(), sh.n);
            HIP(hipStreamSynchronize(stream.handle));

            std::vector<double> us;
            for (int r = 0; r < 30; ++r) {
                HIP(hipEventRecord(ev0.handle, stream.handle));
                launch_bf16_linear<true>(stream.handle, d_w.as<uint16_t>(), d_x.as<uint16_t>(),
                                         sh.k, m, sh.n, sh.k, d_out.as<uint16_t>(), sh.n);
                HIP(hipEventRecord(ev1.handle, stream.handle));
                HIP(hipEventSynchronize(ev1.handle));
                float ms = 0.0f;
                HIP(hipEventElapsedTime(&ms, ev0.handle, ev1.handle));
                us.push_back(double(ms) * 1000.0);
            }
            auto st = timing(us);
            double bytes = double(sh.n) * sh.k * 2.0 + double(m) * sh.k * 2.0 +
                           double(m) * sh.n * 2.0;
            double gbps = bytes / (st.p50 * 1e3);
            double tflops = (2.0 * double(m) * sh.n * sh.k) / (st.p50 * 1e6);
            std::cout << std::fixed << std::setprecision(2)
                      << "{\"op\":\"" << sh.name << "\",\"m\":" << m << ",\"n\":" << sh.n
                      << ",\"k\":" << sh.k << ",\"parity_rel_l2_ok\":true"
                      << ",\"p50_us\":" << st.p50 << ",\"p95_us\":" << st.p95
                      << ",\"gb_s\":" << gbps << ",\"tflops\":" << tflops << "}\n";
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "muse-w4a16 error: " << e.what() << '\n';
        return 1;
    }
}
