#include "reduction.hpp"
#include "gate_up.hpp"
#include "check_pipeline.hpp"
#include "gemv_lanes.hpp"
#include <sstream>
#include <cstring>
#include <iostream>
using namespace muse;

namespace {
void check_pairs(const GemvInput &in, std::ostream &report) {
    require_gate_up(in);
    auto meta = in.emulate(Meta);
    auto grouped = in.emulate(Grouped);
    auto run = [&]<Mode mode>() {
        std::vector<float> out(in.n);
        gate_up_cpu<mode>(in.codes.data(), in.params.data(), in.a.data(), in.sums.data(),
                          in.sx, in.k / 256, in.n / 2, out.data());
        report << R"({"backend":"cpu","op":"gate_up","revision":)" << json_string(MUSE_REVISION)
               << ",\"seed\":" << in.seed << ",\"mode\":" << json_string(names[mode])
               << ",\"pairs\":" << in.n / 2 << ",\"k\":" << in.k;
        verify_pair(in, mode, out, mode == Grouped ? grouped : meta, report);
        report << ",\"independent_exact\":true}\n";
    };
    run.template operator()<Meta>();
    run.template operator()<Lut>();
    run.template operator()<Grouped>();
}

std::vector<float> execute(const GemvInput &input, const Kernel &kernel) {
    if (!kernel.tiled)
        return input.emulate(kernel.mode);
    switch (kernel.lanes) {
    case 8: return simulate_lanes<8>(input);
    case 16: return simulate_lanes<16>(input);
    case 32: return simulate_lanes<32>(input);
    case 64: return simulate_lanes<64>(input);
    default: throw std::runtime_error("invalid tiled kernel");
    }
}

void check_catalog(const GemvInput &in, std::ostream &report, bool all, std::string_view id) {
    std::vector<float> output(in.n);
    Request request{1, in.n, in.k, gemv_layout, gemv_dtype,
                    reinterpret_cast<uintptr_t>(in.codes.data()), reinterpret_cast<uintptr_t>(in.params.data()),
                    reinterpret_cast<uintptr_t>(in.a.data()), reinterpret_cast<uintptr_t>(in.sums.data()),
                    reinterpret_cast<uintptr_t>(output.data())};
    auto meta = in.emulate(Meta);
    if (error(meta, in.meta).rel_l2 >= 1e-5)
        throw std::runtime_error("invalid Meta reference");
    auto check = [&](std::string_view requested) {
        const auto *kernel = resolve(requested, request);
        if (!kernel)
            throw std::runtime_error("incompatible GEMV request");
        const auto &k = *kernel;
        const auto result = k.mode == Meta ? meta : execute(in, k);
        std::copy(result.begin(), result.end(), output.begin());
        auto base = error(output, in.meta);
        auto own = k.mode == Meta || k.mode == Lut ? base : error(output, in.grouped);
        if (own.rel_l2 >= 1e-5 || (k.tiled && own.max_abs != 0) ||
            (k.mode == Lut && std::memcmp(meta.data(), output.data(), in.n * sizeof(float))))
            throw std::runtime_error("catalog mismatch for " + std::string(k.id));
        report << std::setprecision(17) << "{\"backend\":\"cpu\",\"revision\":" << json_string(MUSE_REVISION)
               << ",\"seed\":" << in.seed << ",\"op\":" << json_string(find_shape(1, in.n, in.k)->op)
               << ",\"m\":1,\"n\":" << in.n << ",\"k\":" << in.k
               << ",\"layout\":" << json_string(request.layout) << ",\"dtype\":" << json_string(request.dtype)
               << ",\"kernel_id\":" << json_string(k.id) << ",\"mode\":" << json_string(names[k.mode])
               << ",\"fallback\":" << (requested == k.id ? "false" : "true")
               << ",\"lanes\":" << k.lanes << ",\"codes_alignment\":" << k.alignment
               << ",\"rel_l2\":" << own.rel_l2 << ",\"max_abs\":" << own.max_abs
               << ",\"meta_rel_l2\":" << base.rel_l2 << ",\"meta_max_abs\":" << base.max_abs << "}\n";
    };
    if (all) {
        for (const auto &kernel : catalog)
            if (compatible(kernel, request))
                check(kernel.id);
    } else {
        check(id);
    }
}
} // namespace

int main(int argc, char **argv) try {
    bool compare = argc > 1 && std::string_view(argv[1]) == "--compare-reductions";
    bool lanes = argc > 1 && std::string_view(argv[1]) == "--compare-lanes";
    bool all = argc > 1 && std::string_view(argv[1]) == "--catalog";
    bool single = argc > 1 && std::string_view(argv[1]) == "--kernel";
    bool pairs = argc > 1 && std::string_view(argv[1]) == "--gate-up";
    bool pipelines = argc > 1 && std::string_view(argv[1]) == "--compare-pipelines";
    int first = single ? 3 : (compare || lanes || all || pipelines || pairs ? 2 : 1);
    std::ostringstream report;
    if (argc <= first)
        throw std::runtime_error("usage: muse-check-gemv [--gate-up|--compare-reductions|--compare-lanes|--compare-pipelines|--catalog|--kernel ID] CASE.bin ...");
    for (int i = first; i < argc; ++i) {
        GemvInput in(argv[i]);
        if (pairs) {
            check_pairs(in, report);
            continue;
        }
        if (pipelines) {
            switch (in.k / 256) {
            case 16: check_pipelines<16>(in, report); break;
            case 26: check_pipelines<26>(in, report); break;
            case 78: check_pipelines<78>(in, report); break;
            default: throw std::runtime_error("unsupported group count");
            }
            continue;
        }
        if (all || single) {
            check_catalog(in, report, all, single ? argv[2] : "");
            continue;
        }
        if (lanes) {
            check_lanes<8>(in, report);
            check_lanes<16>(in, report);
            check_lanes<32>(in, report);
            check_lanes<64>(in, report);
            continue;
        }
        if (compare) {
            ReductionErrors(in, in.emulate(Grouped), in.emulate(GroupedRow)).write(in, report);
            report << ",\"backend\":\"cpu\"}\n";
            continue;
        }
        std::vector<float> rounded;
        for (auto mode : modes) {
            auto actual = in.emulate(mode);
            auto meta = error(actual, in.meta);
            auto e = mode == Grouped ? error(actual, in.grouped) : meta;
            if (mode == Meta)
                rounded = actual;
            if (e.rel_l2 >= 1e-5 ||
                (mode == Lut && std::memcmp(actual.data(), rounded.data(), in.n * sizeof(float)) != 0))
                throw std::runtime_error("CPU reduction mismatch");
            std::cout << "CPU " << in.n << "x" << in.k << " " << names[mode] << " rel_l2=" << e.rel_l2
                      << " max_abs=" << e.max_abs << " meta_max_abs=" << meta.max_abs
                      << " dots_checked=" << (mode == Grouped ? in.params.size() : 0)
                      << " meta_rel_l2=" << meta.rel_l2
                      << '\n';
        }
    }
    std::cout << report.str();
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
