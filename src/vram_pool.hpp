#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <stdexcept>

namespace muse {

struct VramSlab {
    size_t offset = 0;
    size_t bytes = 0;
    bool valid() const { return bytes > 0; }
};

struct BlockTransferOp {
    bool local = false;
    int start = 0;
    int count = 0;
    void *host = nullptr;
};

struct DeviceBlockOp {
    bool local = false;
    int start = 0;
    int count = 0;
    VramSlab slab{};
};

// Address-ordered coalescing free-list allocator over a fixed HBM2 pool region.
// All allocations and sizes are aligned to kAlign (256 bytes) to match GPU uint4/DMA alignment.
class VramAllocator {
  public:
    static constexpr size_t kAlign = 256;

    explicit VramAllocator(size_t capacity_bytes) : capacity_(capacity_bytes & ~(kAlign - 1)) {
        if (capacity_ > 0)
            free_by_off_.emplace(0, capacity_);
    }

    VramAllocator(const VramAllocator &) = delete;
    VramAllocator &operator=(const VramAllocator &) = delete;

    size_t capacity() const { return capacity_; }
    size_t used() const { return used_; }
    size_t free_bytes() const { return capacity_ - used_; }

    bool alloc(size_t raw_bytes, VramSlab &out) {
        out = {};
        if (raw_bytes == 0 || capacity_ == 0)
            return false;
        const size_t need = align_up(raw_bytes);
        if (need == 0 || need > capacity_ - used_)
            return false;
        for (auto it = free_by_off_.begin(); it != free_by_off_.end(); ++it) {
            if (it->second < need)
                continue;
            const size_t off = it->first;
            const size_t rem = it->second - need;
            free_by_off_.erase(it);
            if (rem > 0)
                free_by_off_.emplace(off + need, rem);
            used_ += need;
            out = VramSlab{off, need};
            return true;
        }
        return false;
    }

    void free(VramSlab slab) {
        if (!slab.valid())
            return;
        if (slab.offset > capacity_ || slab.bytes > capacity_ - slab.offset ||
            (slab.offset & (kAlign - 1)) != 0 || (slab.bytes & (kAlign - 1)) != 0) {
            throw std::invalid_argument("invalid VramSlab passed to VramAllocator::free");
        }
        if (slab.bytes > used_)
            throw std::invalid_argument("VramAllocator double-free or underflow");
        used_ -= slab.bytes;

        size_t off = slab.offset;
        size_t len = slab.bytes;
        auto it = free_by_off_.lower_bound(off);
        if (it != free_by_off_.begin()) {
            auto prev = std::prev(it);
            if (prev->first + prev->second == off) {
                off = prev->first;
                len += prev->second;
                free_by_off_.erase(prev);
            }
        }
        if (it != free_by_off_.end() && off + len == it->first) {
            len += it->second;
            free_by_off_.erase(it);
        }
        free_by_off_.emplace(off, len);
    }

  private:
    static size_t align_up(size_t n) {
        constexpr size_t mask = kAlign - 1;
        if (n > (size_t(-1) - mask))
            return 0;
        return (n + mask) & ~mask;
    }

    size_t capacity_ = 0;
    size_t used_ = 0;
    std::map<size_t, size_t> free_by_off_;
};

} // namespace muse
