#include "hip_bench.hpp"
#include "gemv.hpp"
#include "reduction.hpp"
#include "dispatch.hpp"
#include <filesystem>
#include <optional>
#include <span>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <sys/utsname.h>

using namespace muse;
namespace {
constexpr int warmup = 6, repeats = 60;
struct Result {
    Error own{}, meta{};
    bool exact = false;
    std::string rejected;
    hipFuncAttributes resources{};
    std::vector<double> gpu, wall;
};

void verify_local(const GemvInput &input, Buffer &codes, Buffer &a, hipStream_t stream) {
    // Keep each transfer below 10 MiB, starting on a row boundary.
    constexpr unsigned chunk = 1024;
    unsigned row_words = input.k / 8;
    std::vector<int32_t> dots(chunk * row_words + 2);
    Buffer raw;
    raw.allocate(dots.size() * sizeof(int32_t));
    for (unsigned row = 0; row < input.n; row += chunk) {
        unsigned count = std::min(chunk, input.n - row) * row_words;
        size_t bytes = (count + 2) * sizeof(int32_t);
        HIP(hipMemsetAsync(raw.ptr, 0x7f, bytes, stream));
        audit_local<<<(count + 127) / 128, 128, 0, stream>>>(
            codes.as<uint32_t>() + row * row_words, a.as<uint32_t>(), row_words,
            count, raw.as<int32_t>() + 1);
        HIP(hipGetLastError());
        HIP(hipMemcpyAsync(dots.data(), raw.ptr, bytes, hipMemcpyDeviceToHost, stream));
        HIP(hipStreamSynchronize(stream));
        if (dots.front() != 0x7f7f7f7f || dots[count + 1] != 0x7f7f7f7f)
            throw std::runtime_error("local dot canary changed");
        for (unsigned i = 0; i < count; ++i)
            input.check_local(row * row_words + i, dots[i + 1]);
    }
}

enum class Suite { Default, Reductions, Lanes, Tune, Dispatch };
constexpr std::array standard{meta_kernel, grouped_kernel, lut_kernel};
constexpr std::array reduction{meta_kernel, grouped_kernel, row_kernel};
constexpr std::array layouts{meta_kernel, tile8, tile16, tile32, tile64};

template <unsigned Groups>
void measure(const GemvInput &input, hipStream_t stream, std::ostream &report, Suite suite) {
    bool compare = suite == Suite::Reductions;
    bool lanes = suite == Suite::Lanes;
    std::span<const Kernel> active = standard;
    if (compare) active = reduction;
    if (lanes) active = layouts;
    bool dispatch = suite == Suite::Dispatch;
    bool tune = suite == Suite::Tune || dispatch;
    std::array<Kernel, tuning.size()> candidates{};
    if (tune) {
        for (size_t i = 0; i < tuning.size(); ++i)
            candidates[i] = tuning[i].kernel;
        active = candidates;
    }
    auto block_size = [&](size_t i) { return tune ? tuning[i].threads : 128u; };
    hipDeviceProp_t p{};
    HIP(hipGetDeviceProperties(&p, 0));
    if (input.k != Groups * 256 || input.n % 16)
        throw std::runtime_error("unexpected GEMV tile shape");
    Buffer codes, params, a, sums, out;
    upload(codes, input.codes, stream);
    upload(params, input.params, stream);
    upload(a, input.a, stream);
    upload(sums, input.sums, stream);
    const size_t bytes = (input.n + 2) * sizeof(float);
    out.allocate(bytes);
    Request request{1, input.n, input.k, gemv_layout, gemv_dtype,
                    reinterpret_cast<uintptr_t>(codes.ptr), reinterpret_cast<uintptr_t>(params.ptr),
                    reinterpret_cast<uintptr_t>(a.ptr), reinterpret_cast<uintptr_t>(sums.ptr),
                    reinterpret_cast<uintptr_t>(out.as<float>() + 1)};
    char pci[32]{};
    HIP(hipDeviceGetPCIBusId(pci, sizeof(pci), 0));
    int driver, runtime;
    HIP(hipDriverGetVersion(&driver));
    HIP(hipRuntimeGetVersion(&runtime));
    auto device = std::string(p.name) + " " + p.gcnArchName + " " + pci;
    utsname host{};
    if (uname(&host) != 0)
        throw std::runtime_error("cannot determine kernel release");
    auto stack = std::string("HIP ") + std::to_string(runtime) + " driver " + std::to_string(driver) +
                 " clang " + __clang_version__ + " kernel " + host.release;
    const auto op = find_shape(1, input.n, input.k)->op;
    size_t selected = 0;
    std::string requested;
    if (dispatch) {
        // One handshake per loaded case. Only a catalog key crosses stdin.
        std::cout << "{\"revision\":" << json_string(MUSE_REVISION)
                  << ",\"device\":" << json_string(device) << ",\"stack\":" << json_string(stack)
                  << ",\"flags\":" << json_string(MUSE_FLAGS) << ",\"layout\":" << json_string(request.layout)
                  << ",\"dtype\":" << json_string(request.dtype) << ",\"seed\":" << input.seed
                  << ",\"binary_bytes\":" << std::filesystem::file_size("/proc/self/exe")
                  << ",\"wave\":" << p.warpSize << ",\"warmup\":" << warmup
                  << ",\"op\":" << json_string(op) << ",\"m\":1,\"n\":" << input.n
                  << ",\"k\":" << input.k << "}" << std::endl;
        if (!std::getline(std::cin, requested))
            throw std::runtime_error("missing dispatch selection");
        selected = dispatch_index(requested, request);
    } else {
        for (const auto &kernel : active)
            if (!compatible(kernel, request))
                throw std::runtime_error("incompatible kernel " + std::string(kernel.id));
    }
    if (!dispatch) {
        // 0x7f7f7f7f cannot be a dot (absolute bound 256 * 127 * 15).
        constexpr int32_t guard = 0x7f7f7f7f;
        std::vector<int32_t> dots(input.params.size() + 2);
        Buffer raw;
        size_t size = dots.size() * sizeof(int32_t);
        raw.allocate(size);
        HIP(hipMemsetAsync(raw.ptr, 0x7f, size, stream));
        audit_dots<<<input.n / 4, 128, 0, stream>>>(codes.as<uint32_t>(), a.as<uint32_t>(),
                                                   input.k / 256, raw.as<int32_t>() + 1);
        HIP(hipGetLastError());
        HIP(hipMemcpyAsync(dots.data(), raw.ptr, size, hipMemcpyDeviceToHost, stream));
        HIP(hipStreamSynchronize(stream));
        if (dots.front() != guard || dots.back() != guard)
            throw std::runtime_error("dot canary changed");
        for (unsigned j = 0; j < input.params.size(); ++j)
            input.check_dot(j, dots[j + 1]);
    }
    if (compare || suite == Suite::Tune)
        verify_local(input, codes, a, stream);
    std::array<Result, tuning.size()> results;
    auto launch = [&]<Mode mode>() {
        gemv<mode><<<input.n / 4, 128, 0, stream>>>(codes.as<uint32_t>(), params.as<Params>(),
                                                    a.as<uint32_t>(), sums.as<int32_t>(), input.sx,
                                                    input.k / 256, out.as<float>() + 1);
    };
    auto tiled = [&]<unsigned L>(unsigned threads) {
        tiled_gemv<L, Groups><<<input.n / (threads / L), threads, 0, stream>>>(
            codes.as<uint32_t>(), params.as<Params>(), a.as<uint32_t>(), sums.as<int32_t>(),
            input.sx, out.as<float>() + 1);
    };
    // Use the same specialization for resource queries and dispatch.
    auto pipeline_function = [&](size_t idx, bool launch_now) -> const void * {
        const auto &c = tuning[idx];
        auto select = [&]<unsigned U, unsigned P>() -> const void * {
            if (launch_now)
                pipeline_gemv<Groups, U, P><<<input.n / 4, 128, 0, stream>>>(
                    codes.as<uint32_t>(), params.as<Params>(), a.as<uint32_t>(), sums.as<int32_t>(),
                    input.sx, out.as<float>() + 1);
            return reinterpret_cast<const void *>(pipeline_gemv<Groups, U, P>);
        };
        switch (c.unroll * 10 + c.prefetch) {
        case 11: return select.template operator()<1, 1>();
        case 12: return select.template operator()<1, 2>();
        case 20: return select.template operator()<2, 0>();
        case 21: return select.template operator()<2, 1>();
        case 22: return select.template operator()<2, 2>();
        case 40: return select.template operator()<4, 0>();
        case 41: return select.template operator()<4, 1>();
        case 42: return select.template operator()<4, 2>();
        default: throw std::runtime_error("unknown pipeline configuration");
        }
    };
    auto pipelined = [&](size_t i) {
        return tune && (tuning[i].unroll != 1 || tuning[i].prefetch != 0);
    };
    auto run = [&](size_t idx) {
        if (pipelined(idx)) {
            pipeline_function(idx, true);
            HIP(hipGetLastError());
            return;
        }
        const auto &v = active[idx];
        switch (v.mode) {
        case Meta:
            launch.template operator()<Meta>();
            break;
        case Grouped:
            if (!v.tiled) {
                launch.template operator()<Grouped>();
                break;
            }
            switch (v.lanes) {
            case 8: tiled.template operator()<8>(block_size(idx)); break;
            case 16: tiled.template operator()<16>(block_size(idx)); break;
            case 32: tiled.template operator()<32>(block_size(idx)); break;
            case 64: tiled.template operator()<64>(block_size(idx)); break;
            default: throw std::runtime_error("unsupported lanes");
            }
            break;
        case GroupedRow:
            launch.template operator()<GroupedRow>();
            break;
        case Lut:
            launch.template operator()<Lut>();
            break;
        }
        HIP(hipGetLastError());
    };
    const void *functions[] = {reinterpret_cast<const void *>(gemv<Meta>),
                               reinterpret_cast<const void *>(gemv<Grouped>),
                               reinterpret_cast<const void *>(gemv<Lut>),
                               reinterpret_cast<const void *>(gemv<GroupedRow>)};
    auto function = [&](const Kernel &kernel) -> const void * {
        if (!kernel.tiled)
            return functions[kernel.mode];
        switch (kernel.lanes) {
        case 8: return reinterpret_cast<const void *>(tiled_gemv<8, Groups>);
        case 16: return reinterpret_cast<const void *>(tiled_gemv<16, Groups>);
        case 32: return reinterpret_cast<const void *>(tiled_gemv<32, Groups>);
        case 64: return reinterpret_cast<const void *>(tiled_gemv<64, Groups>);
        default: throw std::runtime_error("unsupported lanes");
        }
    };
    std::vector<float> by_group;
    std::optional<ReductionErrors> reductions;
    std::vector<float> guarded(input.n + 2), rounded;
    for (size_t idx = 0; idx < active.size(); ++idx) {
        if (dispatch && idx != 0 && idx != selected)
            continue;
        auto m = active[idx].mode;
        auto &r = results[idx];
        r.gpu.reserve(repeats + active.size());
        r.wall.reserve(repeats + active.size());
        auto fn = pipelined(idx) ? pipeline_function(idx, false) : function(active[idx]);
        HIP(hipFuncGetAttributes(&r.resources, fn));
        if (tune) {
            r.rejected = reject_config(tuning[idx], request, p.warpSize, r.resources.sharedSizeBytes,
                                       r.resources.maxThreadsPerBlock);
            if (!r.rejected.empty()) {
                if (m == Meta) throw std::runtime_error(r.rejected);
                continue;
            }
        }
        HIP(hipMemsetAsync(out.ptr, 0xff, bytes, stream));
        run(idx);
        HIP(hipMemcpyAsync(guarded.data(), out.ptr, bytes, hipMemcpyDeviceToHost, stream));
        HIP(hipStreamSynchronize(stream));
        if (std::bit_cast<uint32_t>(guarded.front()) != UINT32_MAX ||
            std::bit_cast<uint32_t>(guarded.back()) != UINT32_MAX)
            throw std::runtime_error("output canary changed");
        std::vector<float> y(guarded.begin() + 1, guarded.end() - 1);
        if (tune && m != Meta && !std::all_of(y.begin(), y.end(), [](float x){ return std::isfinite(x); })) {
            r.rejected = "non-finite output";
            continue;
        }
        r.meta = error(y, input.meta);
        r.own = (m == Grouped || m == GroupedRow) ? error(y, input.grouped) : r.meta;
        if (lanes && m == Grouped && r.own.max_abs != 0)
            throw std::runtime_error("layout changed grouped output, lanes=" +
                                     std::to_string(active[idx].lanes));
        if (compare && m == Grouped)
            by_group = y;
        if (compare && m == GroupedRow)
            reductions.emplace(input, by_group, y);
        if (m == Meta)
            rounded = y;
        r.exact = std::memcmp(rounded.data(), y.data(), input.n * sizeof(float)) == 0;
        if (r.own.rel_l2 >= 1e-5)
            r.rejected = "reference error";
        else if (m == Lut && !r.exact)
            r.rejected = "LUT differs from Meta";
        else if (active[idx].tiled && r.own.max_abs != 0)
            r.rejected = "tiled output differs from grouped";
        if (!r.rejected.empty() && (!tune || m == Meta))
            throw std::runtime_error(std::string(names[m]) + ": " + r.rejected);
    }
    if (dispatch) {
        const auto &candidate = results[selected];
        if (!candidate.rejected.empty() || !candidate.exact) {
            selected = 0;
            HIP(hipMemcpyAsync(out.as<float>() + 1, rounded.data(), input.n * sizeof(float),
                               hipMemcpyHostToDevice, stream));
            HIP(hipStreamSynchronize(stream));
        }
        const auto &used = tuning[selected];
        report << std::setprecision(17) << "{\"backend\":\"hip\",\"op\":" << json_string(op)
               << ",\"candidate\":" << json_string(candidate_id(used))
               << ",\"kernel_id\":" << json_string(used.kernel.id)
               << ",\"fallback\":" << (candidate_id(used) != requested ? "true" : "false")
               << ",\"meta_exact\":true,\"meta_rel_l2\":" << results[selected].meta.rel_l2
               << ",\"meta_max_abs\":" << results[selected].meta.max_abs << "}\n";
        return;
    }
    std::vector<size_t> eligible;
    for (size_t i = 0; i < active.size(); ++i)
        if (results[i].rejected.empty())
            eligible.push_back(i);
    Event start, stop;
    for (int i = 0; i < warmup; ++i)
        for (size_t idx : eligible)
            run(idx);
    HIP(hipStreamSynchronize(stream));
    using Clock = std::chrono::steady_clock;
    int rounds = tune ? ((repeats + eligible.size() - 1) / eligible.size()) * eligible.size() : repeats;
    for (int i = 0; i < rounds; ++i) {
        for (size_t j = 0; j < eligible.size(); ++j) {
            size_t idx = eligible[(i + j) % eligible.size()];
            auto before = Clock::now();
            HIP(hipEventRecord(start.handle, stream));
            run(idx);
            HIP(hipEventRecord(stop.handle, stream));
            HIP(hipEventSynchronize(stop.handle));
            auto after = Clock::now();
            float ms;
            HIP(hipEventElapsedTime(&ms, start.handle, stop.handle));
            results[idx].gpu.push_back(ms * 1000.);
            results[idx].wall.push_back(
                std::chrono::duration<double, std::micro>(after - before).count());
        }
    }
    if (compare) {
        reductions.value().write(input, report);
        report << ",\"op\":" << json_string(op) << ",\"layout\":" << json_string(gemv_layout)
               << ",\"dtype\":" << json_string(gemv_dtype) << ",\"m\":1";
        report << ",\"backend\":\"hip\",\"device\":" << json_string(device)
               << ",\"stack\":" << json_string(stack) << ",\"flags\":" << json_string(MUSE_FLAGS)
               << ",\"warmup\":" << warmup << ",\"repeats\":" << repeats;
        auto base = timing(results[0].gpu);
        for (size_t idx = 0; idx < active.size(); ++idx) {
            auto m = active[idx].mode;
            auto gpu = timing(results[idx].gpu);
            auto wall = timing(results[idx].wall);
            report << ",\"" << names[m] << "\":{\"kernel_id\":" << json_string(active[idx].id)
                   << ",\"gpu_p50_us\":" << gpu.p50
                   << ",\"gpu_p95_us\":" << gpu.p95 << ",\"wall_p50_us\":" << wall.p50
                   << ",\"wall_p95_us\":" << wall.p95 << ",\"speedup_p50_vs_meta\":" << base.p50 / gpu.p50
                   << ",\"speedup_p95_vs_meta\":" << base.p95 / gpu.p95
                   << ",\"num_regs\":" << results[idx].resources.numRegs << "}";
        }
        report << "}\n";
        return;
    }
    for (size_t idx = 0; idx < active.size(); ++idx) {
        auto m = active[idx].mode;
        auto &r = results[idx];
        if (lanes && m == Meta)
            continue;
        report << std::setprecision(17) << "{\"mode\":" << json_string(names[m]);
        unsigned l = active[idx].lanes;
        if (lanes) {
            auto gpu = timing(r.gpu);
            auto base = timing(results[0].gpu);
            report << ",\"lanes\":" << l << ",\"load_bits\":" << (l < 32 ? 1024 / l : 32)
                   << ",\"meta_p50_us\":" << base.p50 << ",\"meta_p95_us\":" << base.p95
                   << ",\"speedup_p50_vs_meta\":" << base.p50 / gpu.p50
                   << ",\"speedup_p95_vs_meta\":" << base.p95 / gpu.p95;
        }
        report << ",\"revision\":" << json_string(MUSE_REVISION)
               << ",\"device\":" << json_string(device) << ",\"stack\":" << json_string(stack)
               << ",\"flags\":" << json_string(MUSE_FLAGS)
               << ",\"layout\":" << json_string(gemv_layout) << ",\"seed\":" << input.seed
               << ",\"op\":" << json_string(op) << ",\"dtype\":" << json_string(gemv_dtype)
               << ",\"kernel_id\":" << json_string(active[idx].id)
               << ",\"m\":1,\"n\":" << input.n << ",\"k\":" << input.k << ",\"warmup\":" << warmup
               << ",\"repeats\":" << rounds;
        if (tune) {
            report << ",\"threads\":" << block_size(idx) << ",\"lanes\":" << l
                   << ",\"unroll\":" << tuning[idx].unroll << ",\"prefetch\":" << tuning[idx].prefetch
                   << ",\"wave\":" << p.warpSize << ",\"backend\":\"hip\",\"meta_exact\":"
                   << (r.exact ? "true" : "false")
                   << ",\"binary_bytes\":" << std::filesystem::file_size("/proc/self/exe");
            if (!r.rejected.empty()) {
                report << ",\"correct\":false,\"reason\":" << json_string(r.rejected) << "}\n";
                continue;
            }
        }
        auto gpu = timing(r.gpu), wall = timing(r.wall);
        report << ",\"correct\":true,\"rel_l2\":" << r.own.rel_l2
               << ",\"dots_checked\":" << (m == Grouped ? input.params.size() : 0)
               << ",\"max_abs\":" << r.own.max_abs << ",\"meta_rel_l2\":" << r.meta.rel_l2
               << ",\"meta_max_abs\":" << r.meta.max_abs << ",\"gpu_p50_us\":" << gpu.p50
               << ",\"gpu_p95_us\":" << gpu.p95 << ",\"wall_p50_us\":" << wall.p50
               << ",\"wall_p95_us\":" << wall.p95 << ",\"num_regs\":" << r.resources.numRegs
               << ",\"lds_bytes\":" << r.resources.sharedSizeBytes
               << ",\"local_bytes\":" << r.resources.localSizeBytes << "}\n";
    }
}
} // namespace
int main(int argc, char **argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--tune-plan") {
        for (const auto &shape : shapes) {
            for (const auto &c : tuning) {
                std::cout << "{\"op\":" << json_string(shape.op) << ",\"n\":" << shape.n
                          << ",\"k\":" << shape.k << ",\"m\":1,\"kernel_id\":" << json_string(c.kernel.id)
                          << ",\"lanes\":" << c.kernel.lanes << ",\"threads\":" << c.threads
                          << ",\"unroll\":" << c.unroll << ",\"prefetch\":" << c.prefetch
                          << ",\"load_bits\":" << c.kernel.alignment * 8
                          << ",\"binary_bytes\":" << std::filesystem::file_size("/proc/self/exe")
                          << "}\n";
            }
        }
        return 0;
    }
    Suite suite = Suite::Default;
    if (argc > 1 && std::string_view(argv[1]) == "--compare-reductions") suite = Suite::Reductions;
    if (argc > 1 && std::string_view(argv[1]) == "--compare-lanes") suite = Suite::Lanes;
    if (argc > 1 && std::string_view(argv[1]) == "--tune") suite = Suite::Tune;
    if (argc > 1 && std::string_view(argv[1]) == "--dispatch") suite = Suite::Dispatch;
    int first = suite == Suite::Default ? 1 : 2;
    if (argc <= first)
        throw std::runtime_error("usage: muse-bench [--compare-reductions|--compare-lanes|--tune|--dispatch] CASE.bin ...");
    require_mi50();
    Stream stream;
    std::ostringstream report;
    for (int i = first; i < argc; ++i) {
        GemvInput input(argv[i]);
        switch (input.k) {
        case 4096: measure<16>(input, stream.handle, report, suite); break;
        case 6656: measure<26>(input, stream.handle, report, suite); break;
        case 19968: measure<78>(input, stream.handle, report, suite); break;
        default: throw std::runtime_error("unsupported GEMV width");
        }
    }
    std::cout << report.str();
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
