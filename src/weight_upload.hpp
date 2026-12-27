#pragma once
#include "container.hpp"
#include "hip_bench.hpp"

namespace muse {

struct WeightUpload {
    const TensorEntry *entry;
    size_t dev_offset;
};

// Upload the planned target tensors before repacking changes their device layout.
inline void upload_weights(const Container &cnt, const std::vector<WeightUpload> &weight_items,
                           void *device, hipStream_t stream, bool verify_tensor_sha) {
    if (weight_items.empty())
        return;
    auto *base = static_cast<char *>(device);
    std::vector<uint8_t> head_sample, tail_sample;
    {
        // Overlap file reads with DMA. Wait only when reusing the same slot.
        constexpr size_t chunk_bytes = 16u << 20;
        struct Slot {
            Event done;
            void *data = nullptr;
            bool pending = false;
            Slot() { HIP(hipHostMalloc(&data, chunk_bytes, hipHostMallocDefault)); }
            ~Slot() {
                if (pending)
                    (void)hipEventSynchronize(done.handle);
                (void)hipHostFree(data);
            }
        } slots[2];
        size_t next = 0;
        for (const auto &it : weight_items) {
            auto file = cnt.open_tensor(*it.entry);
            Sha256 digest;
            const size_t nb = it.entry->nbytes;
            for (size_t off = 0; off < nb; off += chunk_bytes) {
                auto &slot = slots[next++ % 2];
                if (slot.pending)
                    HIP(hipEventSynchronize(slot.done.handle));
                auto *bytes = static_cast<uint8_t *>(slot.data);
                const size_t len = std::min(chunk_bytes, nb - off);
                if (!file.read(reinterpret_cast<char *>(bytes), len))
                    throw std::runtime_error("failed reading tensor: " + it.entry->name);
                if (verify_tensor_sha)
                    digest.update(bytes, len);
                if (&it == &weight_items.front() && off == 0)
                    head_sample.assign(bytes, bytes + std::min<size_t>(256, len));
                if (&it == &weight_items.back()) {
                    const size_t start = std::max(off, nb - std::min<size_t>(nb, 256));
                    if (start < off + len)
                        tail_sample.insert(tail_sample.end(), bytes + (start - off), bytes + len);
                }
                HIP(hipMemcpyAsync(base + it.dev_offset + off, bytes, len,
                                   hipMemcpyHostToDevice, stream));
                HIP(hipEventRecord(slot.done.handle, stream));
                slot.pending = true;
            }
            if (verify_tensor_sha && digest.finish() != it.entry->sha256)
                throw std::runtime_error("tensor SHA-256 mismatch: " + it.entry->name);
        }
        HIP(hipStreamSynchronize(stream));
    }

    // Verify uploaded head and tail bytes on GPU.
    std::vector<uint8_t> rb_head(head_sample.size()), rb_tail(tail_sample.size());
    HIP(hipMemcpy(rb_head.data(), base + weight_items.front().dev_offset, rb_head.size(),
                  hipMemcpyDeviceToHost));
    const auto &last_w = weight_items.back();
    size_t last_off =
        last_w.dev_offset + static_cast<size_t>(last_w.entry->nbytes) - rb_tail.size();
    HIP(hipMemcpy(rb_tail.data(), base + last_off, rb_tail.size(), hipMemcpyDeviceToHost));
    if (rb_head != head_sample || rb_tail != tail_sample)
        throw std::runtime_error("GPU weight upload verification failed");
}

} // namespace muse
