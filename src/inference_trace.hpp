#pragma once
#include <string_view>

namespace muse {
// The coordinator runs each request synchronously on one host thread.
// Only validated serve identifiers (or fixed CLI labels) enter trace records.
struct InferenceTrace {
    inline static thread_local const InferenceTrace *current = nullptr;
    std::string_view request_id;
    const InferenceTrace *previous = current;

    InferenceTrace(bool enabled, std::string_view id) : request_id(id) {
        if (enabled)
            current = this;
    }
    InferenceTrace(const InferenceTrace &) = delete;
    InferenceTrace &operator=(const InferenceTrace &) = delete;
    ~InferenceTrace() { current = previous; }
};
} // namespace muse
