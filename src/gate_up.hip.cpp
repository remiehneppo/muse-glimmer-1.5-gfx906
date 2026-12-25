#include "gate_up_kernels.hpp"

namespace {
template <Mode mode>
void measure(const GemvInput &in, hipStream_t stream, const std::vector<float> &oracle,
             std::ostream &report) {
    Buffer codes, params, a, sums, dst;
    upload(codes, in.codes, stream);
    upload(params, in.params, stream);
    upload(a, in.a, stream);
    upload(sums, in.sums, stream);
    std::vector<float> guarded(in.n + 2);
    size_t bytes = guarded.size() * sizeof(float);
    dst.allocate(bytes);
    unsigned count = in.n / 2;
    auto launch = [&]<unsigned B>(unsigned pairs, unsigned first) {
        project_pair<mode, B><<<(pairs + 3) / 4, 128, 0, stream>>>(
            codes.as<uint32_t>(), params.as<Params>(), a.as<uint32_t>(), sums.as<int32_t>(),
            in.sx, in.k / 256, pairs, first, dst.as<float>() + 1);
        HIP(hipGetLastError());
    };
    auto run = [&](unsigned fused, unsigned pairs) {
        if (fused) launch.template operator()<2>(pairs, 0);
        else {
            launch.template operator()<1>(pairs, 0);
            launch.template operator()<1>(pairs, 1);
        }
    };
    std::array<std::ostringstream, 2> errors;
    for (unsigned fused : {0u, 1u})
        for (unsigned pairs : {count - 1, count}) {
            HIP(hipMemsetAsync(dst.ptr, 0xff, bytes, stream));
            run(fused, pairs);
            HIP(hipMemcpyAsync(guarded.data(), dst.ptr, bytes, hipMemcpyDeviceToHost, stream));
            HIP(hipStreamSynchronize(stream));
            for (unsigned i = 0; i < guarded.size(); ++i)
                if ((i == 0 || i > 2 * pairs) && std::bit_cast<uint32_t>(guarded[i]) != UINT32_MAX)
                    throw std::runtime_error("gate/up guard changed");
            if (std::memcmp(guarded.data() + 1, oracle.data(), pairs * 2 * sizeof(float)))
                throw std::runtime_error("gate/up differs from independent CPU lanes");
            if (pairs == count)
                verify_pair(in, mode, {guarded.begin() + 1, guarded.end() - 1}, oracle, errors[fused]);
        }
    Event start, stop;
    std::array<std::vector<double>, 2> samples;
    for (unsigned i = 0; i < 6; ++i) {
        run(0, count);
        run(1, count);
    }
    HIP(hipStreamSynchronize(stream));
    for (unsigned i = 0; i < 60; ++i)
        for (unsigned j = 0; j < 2; ++j) {
            unsigned fused = (i + j) % 2;
            HIP(hipEventRecord(start.handle, stream));
            run(fused, count);
            HIP(hipEventRecord(stop.handle, stream));
            HIP(hipEventSynchronize(stop.handle));
            float ms;
            HIP(hipEventElapsedTime(&ms, start.handle, stop.handle));
            samples[fused].push_back(ms * 1000.);
        }
    hipDeviceProp_t device{};
    HIP(hipGetDeviceProperties(&device, 0));
    for (unsigned fused : {0u, 1u}) {
        hipFuncAttributes attr{};
        auto fn = fused ? project_pair<mode, 2, float> : project_pair<mode, 1, float>;
        HIP(hipFuncGetAttributes(&attr, reinterpret_cast<const void *>(fn)));
        auto t = timing(samples[fused]);
        report << R"({"backend":"hip","op":"gate_up","revision":)" << json_string(MUSE_REVISION)
               << ",\"device\":" << json_string(device.name) << ",\"seed\":" << in.seed
               << ",\"mode\":" << json_string(names[mode]) << ",\"pairs\":" << count
               << ",\"k\":" << in.k << ",\"launches\":" << 2 - fused
               << ",\"intermediate_bytes\":" << in.n * sizeof(float)
               << ",\"num_regs\":" << attr.numRegs << ",\"local_bytes\":" << attr.localSizeBytes
               << ",\"warmup\":6,\"repeats\":60,\"gpu_p50_us\":" << t.p50
               << ",\"gpu_p95_us\":" << t.p95 << errors[fused].str()
               << ",\"independent_exact\":true}\n";
    }
}
} // namespace

int main(int argc, char **argv) try {
    if (argc != 2) throw std::runtime_error("usage: muse-gate-up gate_up.bin");
    GemvInput in(argv[1]);
    require_gate_up(in);
    require_mi50();
    Stream stream;
    std::ostringstream report;
    auto meta = in.emulate(Meta);
    measure<Meta>(in, stream.handle, meta, report);
    measure<Lut>(in, stream.handle, meta, report);
    measure<Grouped>(in, stream.handle, in.emulate(Grouped), report);
    std::cout << report.str();
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
