#pragma once
#include <hip/hip_runtime.h>
#include <utility>

namespace muse {

// Non-copyable, movable RAII wrapper around an instantiated HIP Graph executable.
class HipGraphSlot {
    hipGraphExec_t exec_ = nullptr;

public:
    HipGraphSlot() = default;
    HipGraphSlot(const HipGraphSlot &) = delete;
    HipGraphSlot &operator=(const HipGraphSlot &) = delete;
    HipGraphSlot(HipGraphSlot &&other) noexcept : exec_(std::exchange(other.exec_, nullptr)) {}
    HipGraphSlot &operator=(HipGraphSlot &&other) noexcept {
        if (this != &other) {
            reset();
            exec_ = std::exchange(other.exec_, nullptr);
        }
        return *this;
    }
    ~HipGraphSlot() { reset(); }

    bool valid() const { return exec_ != nullptr; }

    void reset() {
        if (exec_) {
            (void)hipGraphExecDestroy(exec_);
            exec_ = nullptr;
        }
    }

    template <typename Fn>
    bool capture(hipStream_t stream, Fn &&enqueue_fn) {
        reset();
        hipGraph_t graph = nullptr;
        hipError_t err = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
        if (err == hipSuccess) {
            try {
                enqueue_fn();
                err = hipStreamEndCapture(stream, &graph);
            } catch (...) {
                hipGraph_t abandoned = nullptr;
                (void)hipStreamEndCapture(stream, &abandoned);
                if (abandoned != nullptr)
                    (void)hipGraphDestroy(abandoned);
                (void)hipGetLastError();
                throw;
            }
        }
        if (err == hipSuccess && graph != nullptr) {
            err = hipGraphInstantiate(&exec_, graph, nullptr, nullptr, 0);
            (void)hipGraphDestroy(graph);
            graph = nullptr;
        } else if (graph != nullptr) {
            (void)hipGraphDestroy(graph);
            graph = nullptr;
        }
        if (err != hipSuccess || !exec_) {
            reset();
            (void)hipGetLastError();
            return false;
        }
        return true;
    }

    bool launch(hipStream_t stream) const {
        if (!exec_)
            return false;
        if (hipGraphLaunch(exec_, stream) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        return true;
    }
};

} // namespace muse
