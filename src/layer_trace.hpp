#pragma once
#include "hip_bench.hpp"
#include "inference_trace.hpp"
#include <cstdio>
#include <sstream>
#include <memory>

namespace muse {
// Record boundaries on the compute stream. Only wait at the end of the stack.
// Reuse event handles across sequential passes; never record during graph capture.
class LayerTrace {
    hipStream_t stream_;
    std::unique_ptr<Event[]> events_;
    const char *phase_;
    int pos_, rows_, count_;
    int submitted_ = 0;

    void marker(const char *name) const {
        if (!InferenceTrace::current)
            return;
        const auto id = InferenceTrace::current->request_id;
        std::fprintf(stderr, R"({"event":"%s","request_id":"%.*s","phase":"%s",)"
                     R"("pos":%d,"rows":%d,"count":%d,"submitted":%d})" "\n",
                     name, int(id.size()), id.data(), phase_, pos_, rows_, count_, submitted_);
    }

  public:
    LayerTrace(hipStream_t stream, const char *phase, int pos, int rows, int count)
        : stream_(stream), phase_(phase), pos_(pos), rows_(rows), count_(count) {
        if (!InferenceTrace::current || pos < 0)
            return;
        events_ = std::make_unique<Event[]>(count + 1);
        HIP(hipEventRecord(events_[0].handle, stream_));
        marker("layers_start");
    }

    void completed(int layer) {
        if (events_) {
            HIP(hipEventRecord(events_[layer + 1].handle, stream_));
            submitted_ = layer + 1;
        }
    }

    void finish() {
        if (!events_)
            return;
        HIP(hipEventSynchronize(events_[count_].handle));
        const std::string_view req_id = InferenceTrace::current ? InferenceTrace::current->request_id : std::string_view{};
        std::ostringstream line;
        line << R"({"event":"layers","request_id":")" << req_id
             << R"(","phase":")" << phase_ << R"(","pos":)" << pos_
             << R"(,"rows":)" << rows_ << R"(,"layers":[)";
        for (int i = 0; i < count_; ++i) {
            float ms = 0;
            HIP(hipEventElapsedTime(&ms, events_[i].handle, events_[i + 1].handle));
            line << (i ? "," : "") << R"({"layer":)" << i << R"(,"gpu_us":)" << ms * 1000 << '}';
        }
        line << "]}\n";
        std::fputs(line.str().c_str(), stderr);
        events_.reset();
    }

    ~LayerTrace() {
        if (events_) {
            if (InferenceTrace::current) marker("layers_aborted");
            (void)hipStreamSynchronize(stream_);
            events_.reset();
        }
    }
};
} // namespace muse
