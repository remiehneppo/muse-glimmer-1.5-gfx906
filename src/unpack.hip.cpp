#include "bench_stats.hpp"
#include "hip_bench.hpp"
#include "unpack_case.hpp"
#include <array>
#include <sstream>

using namespace muse;
namespace {
template <unsigned Width>
__global__ void expand(const uint32_t *src, Codes8 *dst, unsigned words) {
    unpack_tile<Width>(src, dst, words, blockIdx.x * blockDim.x + threadIdx.x);
}

__global__ void store_only(Codes8 *dst, unsigned words) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words)
        dst[i] = {0, 0};
}

void measure(unsigned k, hipStream_t stream, std::ostream &report) {
    constexpr unsigned rows = 2049, warmup = 6, repeats = 60;
    constexpr std::array widths{1u, 2u, 4u, 0u};
    hipDeviceProp_t device{};
    HIP(hipGetDeviceProperties(&device, 0));
    int driver, runtime;
    HIP(hipDriverGetVersion(&driver));
    HIP(hipRuntimeGetVersion(&runtime));
    unsigned words = rows * k / 8;
    UnpackCase data(words);
    Buffer src, dst;
    upload(src, data.input, stream);
    if (reinterpret_cast<uintptr_t>(src.ptr) % 16)
        throw std::runtime_error("unaligned W4 input");
    size_t bytes = data.output.size() * sizeof(Codes8);
    dst.allocate(bytes);
    auto out = dst.as<Codes8>() + guard_words;
    auto launch = [&]<unsigned W>() {
        expand<W><<<unpack_blocks(words, W), unpack_threads, 0, stream>>>(src.as<uint32_t>(), out, words);
    };
    auto run = [&](unsigned width) {
        switch (width) {
        case 1: launch.template operator()<1>(); break;
        case 2: launch.template operator()<2>(); break;
        case 4: launch.template operator()<4>(); break;
        default: store_only<<<unpack_blocks(words, 1), unpack_threads, 0, stream>>>(out, words);
        }
        HIP(hipGetLastError());
    };
    for (auto width : widths) {
        HIP(hipMemsetAsync(dst.ptr, 0xff, bytes, stream));
        run(width);
        HIP(hipMemcpyAsync(data.output.data(), dst.ptr, bytes, hipMemcpyDeviceToHost, stream));
        HIP(hipStreamSynchronize(stream));
        data.verify(width == 0);
    }
    std::array<std::vector<double>, widths.size()> times;
    Event start, stop;
    for (unsigned i = 0; i < warmup; ++i)
        for (auto width : widths)
            run(width);
    HIP(hipStreamSynchronize(stream));
    for (unsigned i = 0; i < repeats; ++i)
        for (unsigned j = 0; j < widths.size(); ++j) {
            unsigned idx = (i + j) % widths.size();
            HIP(hipEventRecord(start.handle, stream));
            run(widths[idx]);
            HIP(hipEventRecord(stop.handle, stream));
            HIP(hipEventSynchronize(stop.handle));
            float ms;
            HIP(hipEventElapsedTime(&ms, start.handle, stop.handle));
            times[idx].push_back(ms * 1000.);
        }
    for (unsigned i = 0; i < widths.size(); ++i) {
        auto t = timing(times[i]);
        size_t read = widths[i] ? words * sizeof(uint32_t) : 0;
        size_t written = words * sizeof(Codes8);
        report << "{\"op\":\"" << (widths[i] ? "unpack" : "store_only")
               << "\",\"load_bits\":" << widths[i] * 32 << ",\"n\":" << rows << ",\"k\":" << k
               << ",\"device\":" << json_string(device.name) << ",\"arch\":" << json_string(device.gcnArchName)
               << ",\"driver\":" << driver << ",\"hip\":" << runtime << ",\"clang\":" << json_string(__clang_version__)
               << ",\"warmup\":" << warmup << ",\"repeats\":" << repeats
               << ",\"read_bytes\":" << read << ",\"write_bytes\":" << written
               << ",\"gpu_p50_us\":" << t.p50 << ",\"gpu_p95_us\":" << t.p95
               << ",\"total_GB_s\":" << (read + written) / (1000 * t.p50) << "}\n";
    }
}
} // namespace

int main() try {
    require_mi50();
    Stream stream;
    std::ostringstream report;
    for (unsigned k : {4096, 6656, 19968})
        measure(k, stream.handle, report);
    std::cout << report.str();
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
