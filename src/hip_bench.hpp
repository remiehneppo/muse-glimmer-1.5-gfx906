#pragma once
#include "device.hpp"
#include <vector>

namespace muse {
struct Stream {
    hipStream_t handle{};
    Stream() { HIP(hipStreamCreateWithFlags(&handle, hipStreamNonBlocking)); }
    Stream(const Stream &) = delete;
    Stream &operator=(const Stream &) = delete;
    ~Stream() { (void)hipStreamDestroy(handle); }
};
struct Event {
    hipEvent_t handle{};
    Event() { HIP(hipEventCreate(&handle)); }
    Event(const Event &) = delete;
    Event &operator=(const Event &) = delete;
    ~Event() { (void)hipEventDestroy(handle); }
};

template <class T> void upload(Buffer &buf, const std::vector<T> &src, hipStream_t stream) {
    auto size = src.size() * sizeof(T);
    buf.allocate(size);
    HIP(hipMemcpyAsync(buf.ptr, src.data(), size, hipMemcpyHostToDevice, stream));
}

} // namespace muse
