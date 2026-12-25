#include "hip_bench.hpp"
#include "gate_up.hpp"
#include <sstream>

using namespace muse;

namespace {
__device__ float bf16_weight(unsigned q, Params p) {
    unsigned bits = __float_as_uint((q + float(p.offset)) * float(p.scale));
    return __uint_as_float((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000u);
}

// Keep the same input layout and output positions for one and two launches.
template <Mode mode, unsigned Branches>
__global__ void project_pair(const uint32_t *codes, const Params *params, const uint32_t *a,
                             const int32_t *sums, float sx, unsigned groups, unsigned pairs,
                             unsigned first, float *out) {
    unsigned pair = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (pair >= pairs) return;
    float total[Branches]{};
    for (unsigned g = 0; g < groups; ++g) {
        unsigned i = 64 * g + 2 * lane;
        uint32_t x0 = a[i], x1 = a[i + 1];
        #pragma unroll
        for (unsigned b = 0; b < Branches; ++b) {
            unsigned j = (2 * pair + first + b) * groups + g;
            auto p = params[j];
            uint32_t word = codes[32 * j + lane];
            if constexpr (mode == Grouped) {
                int dot = lane_dot(word, x0, x1);
                for (int d = 16; d; d /= 2) dot += __shfl_down(dot, d, 32);
                total[b] += (dot + sums[g] * float(p.offset)) * float(p.scale);
            } else {
                float value = 0, entry = 0;
                if constexpr (mode == Lut) entry = bf16_weight(lane & 15, p);
                #pragma unroll
                for (unsigned c = 0; c < 8; ++c) {
                    unsigned q = (word >> (8 * (c % 4) + 4 * (c / 4))) & 15;
                    float w = mode == Lut ? __shfl(entry, int(q), 32) : bf16_weight(q, p);
                    value += w * int8_t((c < 4 ? x0 : x1) >> (8 * (c % 4)));
                }
                for (int d = 16; d; d /= 2) value += __shfl_down(value, d, 32);
                total[b] += value;
            }
        }
    }
    if (!lane)
        for (unsigned b = 0; b < Branches; ++b)
            out[2 * pair + first + b] = total[b] * sx;
}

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
        auto fn = fused ? project_pair<mode, 2> : project_pair<mode, 1>;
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
