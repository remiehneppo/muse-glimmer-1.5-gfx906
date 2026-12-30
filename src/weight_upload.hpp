#pragma once
#include "container.hpp"
#include "hip_bench.hpp"
#include "session_coordinator.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
#ifdef MUSE_OPENSSL
#include <openssl/evp.h>
#endif

namespace muse {

struct WeightUpload {
    const TensorEntry *entry;
    size_t dev_offset;
};

namespace detail_upload {

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(const Container &cnt, bool direct_io) {
        int flags = O_RDONLY;
#ifdef O_DIRECT
        if (direct_io)
            flags |= O_DIRECT;
#else
        if (direct_io)
            throw std::runtime_error("--direct-io requested but O_DIRECT is unavailable");
#endif
        fd = ::open(cnt.path().c_str(), flags);
        if (fd < 0)
            throw std::runtime_error("cannot open container fd: " + cnt.path() + " (" +
                                     std::strerror(errno) + ")");
        cnt.verify_fd_identity(fd);
    }
    ScopedFd(const ScopedFd &) = delete;
    ScopedFd &operator=(const ScopedFd &) = delete;
    ~ScopedFd() {
        if (fd >= 0)
            ::close(fd);
    }
};

class FastSha256 {
#ifdef MUSE_OPENSSL
    EVP_MD_CTX *ctx_ = nullptr;
#else
    Sha256 ctx_{};
#endif
public:
    FastSha256() {
#ifdef MUSE_OPENSSL
        ctx_ = EVP_MD_CTX_new();
        if (!ctx_ || EVP_DigestInit_ex(ctx_, EVP_sha256(), nullptr) != 1) {
            if (ctx_)
                EVP_MD_CTX_free(ctx_);
            ctx_ = nullptr;
            throw std::runtime_error("failed to initialize OpenSSL SHA-256 context");
        }
#endif
    }
    FastSha256(const FastSha256 &) = delete;
    FastSha256 &operator=(const FastSha256 &) = delete;
    ~FastSha256() {
#ifdef MUSE_OPENSSL
        if (ctx_)
            EVP_MD_CTX_free(ctx_);
#endif
    }
    void update(const void *data, size_t len) {
#ifdef MUSE_OPENSSL
        if (EVP_DigestUpdate(ctx_, data, len) != 1)
            throw std::runtime_error("OpenSSL SHA-256 update failed");
#else
        ctx_.update(data, len);
#endif
    }
    std::array<uint8_t, 32> finish() {
#ifdef MUSE_OPENSSL
        std::array<uint8_t, 32> out{};
        unsigned int out_len = 0;
        if (EVP_DigestFinal_ex(ctx_, out.data(), &out_len) != 1 || out_len != 32)
            throw std::runtime_error("OpenSSL SHA-256 finalize failed");
        return out;
#else
        return ctx_.finish();
#endif
    }
};

// Reads `len` bytes from `file_off` into `aligned_buf` (which must be 4096-byte aligned when
// `direct_io` is enabled). For O_DIRECT, aligns offset down and length up to 4096 bytes so
// 256-byte-aligned .mi50 v1 tensors never hit EINVAL.
inline const uint8_t *pread_tensor_chunk(int fd, uint8_t *aligned_buf, size_t buf_cap,
                                         uint64_t file_off, size_t len, bool direct_io,
                                         const std::string &tensor_name) {
    if (!direct_io) {
        if (len > buf_cap)
            throw std::runtime_error("upload buffer too small for tensor: " + tensor_name);
        size_t got = 0;
        while (got < len) {
            ssize_t r = ::pread(fd, aligned_buf + got, len - got,
                                static_cast<off_t>(file_off + got));
            if (r < 0) {
                if (errno == EINTR)
                    continue;
                throw std::runtime_error("pread failed for tensor " + tensor_name + ": " +
                                         std::strerror(errno));
            }
            if (r == 0)
                throw std::runtime_error("unexpected EOF reading tensor: " + tensor_name);
            got += size_t(r);
        }
        return aligned_buf;
    }

    constexpr size_t kAlign = 4096;
    if ((reinterpret_cast<uintptr_t>(aligned_buf) % kAlign) != 0)
        throw std::runtime_error("O_DIRECT staging buffer is not 4096-byte aligned");
    uint64_t aligned_off = file_off & ~uint64_t(kAlign - 1);
    size_t lead = static_cast<size_t>(file_off - aligned_off);
    size_t need = lead + len;
    size_t read_len = (need + kAlign - 1) & ~size_t(kAlign - 1);
    if (read_len > buf_cap)
        throw std::runtime_error("O_DIRECT upload buffer too small for tensor: " + tensor_name);

    size_t got = 0;
    while (got < need) {
        ssize_t r = ::pread(fd, aligned_buf + got, read_len - got,
                            static_cast<off_t>(aligned_off + got));
        if (r < 0) {
            if (errno == EINTR)
                continue;
            throw std::runtime_error("O_DIRECT pread failed for tensor " + tensor_name + ": " +
                                     std::strerror(errno));
        }
        if (r == 0)
            throw std::runtime_error("unexpected EOF (O_DIRECT) reading tensor: " + tensor_name);
        if ((got + size_t(r)) % kAlign != 0 && got + size_t(r) < need) {
            // Short, unaligned O_DIRECT read: only accept an aligned prefix;
            // otherwise rewind and fail if no aligned progress is possible.
            size_t new_got = ((got + size_t(r)) / kAlign) * kAlign;
            if (new_got <= got)
                throw std::runtime_error("no aligned progress (O_DIRECT) reading tensor: " + tensor_name);
            got = new_got;
            continue;
        }
        got += size_t(r);
    }
    return aligned_buf + lead;
}

} // namespace detail_upload

// Upload the planned target tensors before repacking changes their device layout.
// Uses a single POSIX FD with parallel pread() workers, dedicated pinned staging buffers,
// and optional parallel OpenSSL SHA-256 verification.
inline void upload_weights(const Container &cnt, const std::vector<WeightUpload> &weight_items,
                           void *device, hipStream_t stream, bool verify_tensor_sha,
                           StartupTiming *timing = nullptr, bool direct_io = false) {
    if (weight_items.empty())
        return;
    using Clock = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };
    size_t total_bytes = 0;
    for (const auto &it : weight_items)
        total_bytes += static_cast<size_t>(it.entry->nbytes);
    if (timing) {
        timing->tensor_count = weight_items.size();
        timing->weight_bytes = total_bytes;
        timing->verify_sha = verify_tensor_sha;
        timing->direct_io = direct_io;
    }

    auto t_open = Clock::now();
    detail_upload::ScopedFd scoped_fd(cnt, direct_io);
    if (timing)
        timing->open_ms += ms_since(t_open);

    auto *base = static_cast<char *>(device);
    std::vector<uint8_t> head_sample, tail_sample;
    {
        constexpr size_t kChunkBytes = 32u << 20;
        constexpr size_t kBufCap = kChunkBytes + 8192u;
        const size_t num_workers =
            std::min<size_t>(weight_items.size(), verify_tensor_sha ? 8u : 4u);

        struct Slot {
            Event done;
            void *data = nullptr;
            bool pending = false;
            Slot() { HIP(hipHostMalloc(&data, kBufCap, hipHostMallocDefault)); }
            Slot(const Slot &) = delete;
            Slot &operator=(const Slot &) = delete;
            ~Slot() {
                if (pending)
                    (void)hipEventSynchronize(done.handle);
                (void)hipHostFree(data);
            }
        };
        auto slots = std::make_unique<Slot[]>(num_workers);

        // LPT (largest tensors first) when hashing; ascending file offset for sequential NVMe.
        std::vector<size_t> order(weight_items.size());
        for (size_t i = 0; i < order.size(); ++i)
            order[i] = i;
        if (verify_tensor_sha) {
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return weight_items[a].entry->nbytes > weight_items[b].entry->nbytes;
            });
        } else {
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return weight_items[a].entry->offset < weight_items[b].entry->offset;
            });
        }

        std::atomic<size_t> next_pos{0};
        std::atomic<bool> failed{false};
        std::mutex err_mtx, stream_mtx, sample_mtx;
        std::exception_ptr first_err;
        std::vector<double> t_read_ms(num_workers, 0.0);
        std::vector<double> t_sha_ms(num_workers, 0.0);
        std::vector<double> t_h2d_ms(num_workers, 0.0);

        auto record_err = [&](std::exception_ptr ep) {
            std::lock_guard<std::mutex> lk(err_mtx);
            if (!first_err)
                first_err = ep;
            failed.store(true, std::memory_order_release);
        };

        std::vector<std::thread> workers;
        struct WorkerGuard {
            std::vector<std::thread> *workers;
            std::atomic<bool> *failed;
            ~WorkerGuard() {
                if (failed)
                    failed->store(true, std::memory_order_release);
                for (auto &th : *workers)
                    if (th.joinable())
                        th.join();
            }
        };
        WorkerGuard guard{&workers, &failed};
        workers.reserve(num_workers);
        for (size_t wid = 0; wid < num_workers; ++wid) {
            workers.emplace_back([&, wid]() {
                auto &slot = slots[wid];
                double local_read = 0.0, local_sha = 0.0, local_h2d = 0.0;
                try {
                    while (!failed.load(std::memory_order_acquire)) {
                        size_t pos = next_pos.fetch_add(1, std::memory_order_relaxed);
                        if (pos >= order.size())
                            break;
                        const size_t item_idx = order[pos];
                        const auto &it = weight_items[item_idx];
                        const size_t nb = static_cast<size_t>(it.entry->nbytes);
                        const bool is_first = (item_idx == 0);
                        const bool is_last = (item_idx + 1 == weight_items.size());

                        std::optional<detail_upload::FastSha256> digest;
                        if (verify_tensor_sha)
                            digest.emplace();
                        for (size_t off = 0; off < nb; off += kChunkBytes) {
                            if (failed.load(std::memory_order_acquire))
                                break;
                            if (slot.pending) {
                                auto t_wait = Clock::now();
                                HIP(hipEventSynchronize(slot.done.handle));
                                local_h2d += ms_since(t_wait);
                                slot.pending = false;
                            }
                            const size_t len = std::min(kChunkBytes, nb - off);
                            auto t_r = Clock::now();
                            const uint8_t *bytes = detail_upload::pread_tensor_chunk(
                                scoped_fd.fd, static_cast<uint8_t *>(slot.data), kBufCap,
                                it.entry->offset + off, len, direct_io, it.entry->name);
                            local_read += ms_since(t_r);

                            if (verify_tensor_sha) {
                                auto t_s = Clock::now();
                                digest->update(bytes, len);
                                local_sha += ms_since(t_s);
                            }
                            if (is_first && off == 0) {
                                std::lock_guard<std::mutex> lk(sample_mtx);
                                head_sample.assign(bytes, bytes + std::min<size_t>(256, len));
                            }
                            if (is_last) {
                                const size_t start = std::max(off, nb - std::min<size_t>(nb, 256));
                                if (start < off + len) {
                                    std::lock_guard<std::mutex> lk(sample_mtx);
                                    tail_sample.insert(tail_sample.end(), bytes + (start - off),
                                                       bytes + len);
                                }
                            }
                            auto t_h = Clock::now();
                            {
                                std::lock_guard<std::mutex> lk(stream_mtx);
                                HIP(hipMemcpyAsync(base + it.dev_offset + off, bytes, len,
                                                   hipMemcpyHostToDevice, stream));
                                HIP(hipEventRecord(slot.done.handle, stream));
                            }
                            local_h2d += ms_since(t_h);
                            slot.pending = true;
                        }
                        if (verify_tensor_sha && !failed.load(std::memory_order_acquire)) {
                            auto t_s = Clock::now();
                            auto got = digest->finish();
                            local_sha += ms_since(t_s);
                            if (got != it.entry->sha256)
                                throw std::runtime_error("tensor SHA-256 mismatch: " +
                                                         it.entry->name);
                        }
                    }
                } catch (...) {
                    record_err(std::current_exception());
                }
                t_read_ms[wid] = local_read;
                t_sha_ms[wid] = local_sha;
                t_h2d_ms[wid] = local_h2d;
            });
        }
        for (auto &th : workers)
            th.join();
        guard.failed = nullptr;
        (void)0;

        auto t_sync = Clock::now();
        HIP(hipStreamSynchronize(stream));
        double sync_ms = ms_since(t_sync);
        for (size_t i = 0; i < num_workers; ++i)
            slots[i].pending = false;

        if (timing) {
            double sum_r = 0.0, sum_s = 0.0, sum_h = 0.0;
            for (size_t wid = 0; wid < num_workers; ++wid) {
                sum_r += t_read_ms[wid];
                sum_s += t_sha_ms[wid];
                sum_h += t_h2d_ms[wid];
            }
            timing->read_ms += sum_r / double(num_workers);
            timing->sha256_ms += sum_s / double(num_workers);
            timing->h2d_ms += (sum_h / double(num_workers)) + sync_ms;
        }
        if (first_err)
            std::rethrow_exception(first_err);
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
