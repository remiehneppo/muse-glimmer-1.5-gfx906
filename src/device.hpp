#pragma once
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <hip/hip_runtime.h>
#include <iostream>
#include <stdexcept>
#include <string>

namespace muse {
inline void check(hipError_t code, const char *op) {
    if (code != hipSuccess)
        throw std::runtime_error(std::string(op) + ": " + hipGetErrorString(code));
}
#define HIP(expr) ::muse::check((expr), #expr)

inline size_t require_mi50() {
    if (std::getenv("HSA_OVERRIDE_GFX_VERSION"))
        throw std::runtime_error("unset HSA_OVERRIDE_GFX_VERSION");
    HIP(hipSetDevice(0));
    hipDeviceProp_t p{};
    HIP(hipGetDeviceProperties(&p, 0));
    char pci[32]{};
    HIP(hipDeviceGetPCIBusId(pci, sizeof(pci), 0));
    std::string bdf(pci);
    for (auto &c : bdf)
        c = char(std::tolower((unsigned char)c));
    auto attr = [&](const char *name) {
        std::ifstream in("/sys/bus/pci/devices/" + bdf + "/" + name);
        std::string s;
        if (!(in >> s))
            throw std::runtime_error("cannot read PCI attribute " + std::string(name));
        return s;
    };
    auto vendor = attr("vendor"), device = attr("device");
    size_t available, total;
    HIP(hipMemGetInfo(&available, &total));
    std::cerr << p.name << " arch=" << p.gcnArchName << " CU=" << p.multiProcessorCount
              << " wave=" << p.warpSize << " PCI=" << bdf << ' ' << vendor << ':' << device
              << " subsystem=" << attr("subsystem_vendor") << ':' << attr("subsystem_device")
              << " VRAM=" << total << " free=" << available << '\n';
    std::string arch(p.gcnArchName);
    bool is_mi50_id = (device == "0x66a0") || (std::string(p.name).find("MI50") != std::string::npos);
    if (vendor != "0x1002" || arch.substr(0, arch.find(':')) != "gfx906" || p.warpSize != 64 ||
        p.multiProcessorCount != 60 || total < (30ULL << 30) || total > (32ULL << 30) ||
        !is_mi50_id)
        throw std::runtime_error("cannot confirm MI50 32 GiB");
    return available;
}

struct Buffer {
    void *ptr = nullptr;
    Buffer() = default;
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() {
        if (ptr)
            (void)hipFree(ptr);
    }
    void allocate(size_t n) {
        if (ptr) {
            (void)hipFree(ptr);
            ptr = nullptr;
        }
        HIP(hipMalloc(&ptr, n));
    }
    template <class T> T *as() const { return static_cast<T *>(ptr); }
};

struct PinnedBuffer {
    void *ptr = nullptr;
    PinnedBuffer() = default;
    PinnedBuffer(const PinnedBuffer &) = delete;
    PinnedBuffer &operator=(const PinnedBuffer &) = delete;
    ~PinnedBuffer() {
        if (ptr)
            (void)hipHostFree(ptr);
    }
    void allocate(size_t n) {
        if (ptr) {
            (void)hipHostFree(ptr);
            ptr = nullptr;
        }
        HIP(hipHostMalloc(&ptr, n, 0));
    }
    template <class T> T *as() const { return static_cast<T *>(ptr); }
};
} // namespace muse
