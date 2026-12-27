#pragma once
#include "container.hpp"
#include "hip_bench.hpp"
#include <chrono>

namespace muse {

struct WeightUpload {
    const TensorEntry *entry;
    size_t dev_offset;
};

struct StartupTiming {
    double open_ms = 0.0;
    double read_ms = 0.0;
    double sha256_ms = 0.0;
    double h2d_ms = 0.0;
    double norms_ms = 0.0;
    double verify_rb_ms = 0.0;
    double repack_ms = 0.0;
    double total_ms = 0.0;
    size_t weight_bytes = 0;
    size_t tensor_count = 0;
    bool verify_sha = false;
};

// Upload the planned target tensors before repacking changes their device layout.
inline void upload_weights(const Container &cnt, const std::vector<WeightUpload> &weight_items,
                           void *device, hipStream_t stream, bool verify_tensor_sha,
                           StartupTiming *timing = nullptr) {
    if (weight_items.empty())
        return;
    using Clock = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };
    if (timing) {
        timing->tensor_count = weight_items.size();
        timing->verify_sha = verify_tensor_sha;
    }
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
            auto t_open = Clock::now();
            auto file = cnt.open_tensor(*it.entry);
            if (timing)
                timing->open_ms += ms_since(t_open);
            Sha256 digest;
            const size_t nb = it.entry->nbytes;
            if (timing)
                timing->weight_bytes += nb;
            for (size_t off = 0; off < nb; off += chunk_bytes) {
                auto &slot = slots[next++ % 2];
                if (slot.pending) {
                    auto t_wait = Clock::now();
                    HIP(hipEventSynchronize(slot.done.handle));
                    if (timing)
                        timing->h2d_ms += ms_since(t_wait);
                }
                auto *bytes = static_cast<uint8_t *>(slot.data);
                const size_t len = std::min(chunk_bytes, nb - off);
                auto t_read = Clock::now();
                if (!file.read(reinterpret_cast<char *>(bytes), len))
                    throw std::runtime_error("failed reading tensor: " + it.entry->name);
                if (timing)
                    timing->read_ms += ms_since(t_read);
                if (verify_tensor_sha) {
                    auto t_sha = Clock::now();
                    digest.update(bytes, len);
                    if (timing)
                        timing->sha256_ms += ms_since(t_sha);
                }
                if (&it == &weight_items.front() && off == 0)
                    head_sample.assign(bytes, bytes + std::min<size_t>(256, len));
                if (&it == &weight_items.back()) {
                    const size_t start = std::max(off, nb - std::min<size_t>(nb, 256));
                    if (start < off + len)
                        tail_sample.insert(tail_sample.end(), bytes + (start - off), bytes + len);
                }
                auto t_h2d = Clock::now();
                HIP(hipMemcpyAsync(base + it.dev_offset + off, bytes, len,
                                   hipMemcpyHostToDevice, stream));
                HIP(hipEventRecord(slot.done.handle, stream));
                if (timing)
                    timing->h2d_ms += ms_since(t_h2d);
                slot.pending = true;
            }
            if (verify_tensor_sha) {
                auto t_sha = Clock::now();
                auto got = digest.finish();
                if (timing)
                    timing->sha256_ms += ms_since(t_sha);
                if (got != it.entry->sha256)
                    throw std::runtime_error("tensor SHA-256 mismatch: " + it.entry->name);
            }
        }
        auto t_sync = Clock::now();
        HIP(hipStreamSynchronize(stream));
        if (timing)
            timing->h2d_ms += ms_since(t_sync);
    }

    // Verify uploaded head and tail bytes on GPU.
    auto t_rb = Clock::now();
    std::vector<uint8_t> rb_head(head_sample.size()), rb_tail(tail_sample.size());
    HIP(hipMemcpy(rb_head.data(), base + weight_items.front().dev_offset, rb_head.size(),
                  hipMemcpyDeviceToHost));
    const auto &last_w = weight_items.back();
    size_t last_off =
        last_w.dev_offset + static_cast<size_t>(last_w.entry->nbytes) - rb_tail.size();
    HIP(hipMemcpy(rb_tail.data(), base + last_off, rb_tail.size(), hipMemcpyDeviceToHost));
    if (rb_head != head_sample || rb_tail != tail_sample)
        throw std::runtime_error("GPU weight upload verification failed");
    if (timing)
        timing->verify_rb_ms += ms_since(t_rb);
}

} // namespace muse
