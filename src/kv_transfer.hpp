#pragma once
#include "device.hpp"
#include "workspace.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace muse {

// Synchronous, chunked save/restore helper for compact all-layer native KV blocks.
// Host layout is tightly packed [plane][logical_token][token_bytes] with no inter-plane padding:
//   - local == true:  39 * 2 planes (K, V per local layer), FP16 (512 B/tok/plane), ring-wrapped
//   - local == false: 13 * 2 planes (K, V per global layer), FP16 (512 B) or Q4 (160 B)/tok/plane
class KvTransfer {
  public:
    static constexpr size_t kMaxStagingBytes = 256ULL << 20; // 256 MiB
    static constexpr size_t kAssistantPlanes = 5u * 2u;      // 5 layers, K + V
    static constexpr int kAssistantWindow = 2048;
    static constexpr size_t kAssistantTokenBytes = 1024u * sizeof(uint16_t); // 2048 B
    static constexpr size_t kAssistantPlaneBytes = size_t(kAssistantWindow) * kAssistantTokenBytes;
    static constexpr size_t kAssistantTotalBytes = kAssistantPlanes * kAssistantPlaneBytes; // 40 MiB

    KvTransfer(void *device_kv, const WorkspacePlan &ws, hipStream_t stream)
        : device_kv_(device_kv), ws_(ws), stream_(stream) {
        validate_plan(ws_);
    }

    KvTransfer(const KvTransfer &) = delete;
    KvTransfer &operator=(const KvTransfer &) = delete;

    ~KvTransfer() {
        if (stage_)
            (void)hipHostFree(stage_);
    }

    size_t bytes(bool local, int count) const {
        const int slots = slot_count(local);
        if (count < 0 || count > slots)
            throw std::invalid_argument("KV transfer count out of range");
        return checked_mul(plane_count(local), checked_mul(size_t(count), token_bytes(local)));
    }

    // Copies `count` logical tokens starting at `absolute_start`:
    //   restore == false: device_kv -> host (save)
    //   restore == true:  host -> device_kv (restore)
    void copy(bool local, int absolute_start, int count, void *host, bool restore) {
        const int slots = slot_count(local);
        if (absolute_start < 0 || count < 0 || absolute_start > ws_.capacity ||
            count > ws_.capacity - absolute_start || count > slots) {
            throw std::invalid_argument("KV transfer range out of bounds");
        }
        if (count == 0)
            return;
        if (!device_kv_)
            throw std::invalid_argument("KV transfer device buffer is null");
        if (!host)
            throw std::invalid_argument("KV transfer host buffer is null");

        const size_t planes = plane_count(local);
        const size_t tok_bytes = token_bytes(local);
        const size_t plane_bytes = checked_mul(size_t(count), tok_bytes);
        const size_t total_bytes = checked_mul(planes, plane_bytes);

        const size_t base_off = local ? 0 : ws_.kv_local_bytes;
        const size_t dev_stride =
            local ? ws_.kv_local_per_layer_kv_bytes : ws_.kv_global_per_layer_kv_bytes;
        uint8_t *dev_base = static_cast<uint8_t *>(device_kv_) + base_off;
        uint8_t *host_base = static_cast<uint8_t *>(host);
        uint8_t *stage = ensure_staging(total_bytes);

        const int first_slot = local ? (absolute_start % slots) : absolute_start;
        const int first_tokens = std::min(count, slots - first_slot);
        const int second_tokens = count - first_tokens;
        const size_t first_dev_off = checked_mul(size_t(first_slot), tok_bytes);
        const size_t first_bytes = checked_mul(size_t(first_tokens), tok_bytes);
        // Blocks are at most one SWA window, below the staging cap.
        if (total_bytes > kMaxStagingBytes)
            throw std::invalid_argument("transfer exceeds staging limit");
        if (restore)
            std::memcpy(stage, host_base, total_bytes);
        auto submit = [&](uint8_t *gpu, uint8_t *cpu, size_t len) {
            if (restore)
                HIP(hipMemcpyAsync(gpu, cpu, len, hipMemcpyHostToDevice, stream_));
            else
                HIP(hipMemcpyAsync(cpu, gpu, len, hipMemcpyDeviceToHost, stream_));
        };
        try {
            for (size_t plane = 0; plane < planes; ++plane) {
                auto gpu = dev_base + plane * dev_stride;
                auto cpu = stage + plane * plane_bytes;
                submit(gpu + first_dev_off, cpu, first_bytes);
                if (second_tokens)
                    submit(gpu, cpu + first_bytes, plane_bytes - first_bytes);
            }
            HIP(hipStreamSynchronize(stream_));
        } catch (...) {
            (void)hipStreamSynchronize(stream_);
            throw;
        }
        if (!restore)
            std::memcpy(host_base, stage, total_bytes);
    }

    void attach_assistant(void *device_kv, size_t kv_bytes) {
        if (!device_kv || kv_bytes != kAssistantTotalBytes)
            throw std::invalid_argument("invalid assistant KV ring buffer");
        assistant_kv_ = device_kv;
    }

    bool has_assistant() const { return assistant_kv_ != nullptr; }

    size_t assistant_bytes(int ctx_len) const {
        if (ctx_len < 0)
            throw std::invalid_argument("assistant ctx_len must be non-negative");
        if (!assistant_kv_ || ctx_len == 0)
            return 0;
        const int kept = std::min(ctx_len, kAssistantWindow);
        return checked_mul(kAssistantPlanes, checked_mul(size_t(kept), kAssistantTokenBytes));
    }

    // Copies the valid portion (up to kAssistantWindow tokens) of the DFlash-2 assistant
    // SWA-2048 BF16 KV ring:
    //   restore == false: assistant_kv_ -> host (save)
    //   restore == true:  host -> assistant_kv_ (restore)
    void copy_assistant(int ctx_len, void *host, bool restore) {
        if (ctx_len < 0)
            throw std::invalid_argument("assistant ctx_len must be non-negative");
        if (!assistant_kv_)
            throw std::invalid_argument("assistant KV buffer is not attached");
        if (ctx_len == 0)
            return;
        if (!host)
            throw std::invalid_argument("assistant KV host buffer is null");

        const int kept = std::min(ctx_len, kAssistantWindow);
        const size_t plane_bytes = checked_mul(size_t(kept), kAssistantTokenBytes);
        const size_t total_bytes = checked_mul(kAssistantPlanes, plane_bytes);
        if (total_bytes > kMaxStagingBytes)
            throw std::invalid_argument("assistant transfer exceeds staging limit");

        uint8_t *dev_base = static_cast<uint8_t *>(assistant_kv_);
        uint8_t *host_base = static_cast<uint8_t *>(host);
        uint8_t *stage = ensure_staging(total_bytes);
        if (restore)
            std::memcpy(stage, host_base, total_bytes);
        auto submit = [&](uint8_t *gpu, uint8_t *cpu, size_t len) {
            if (restore)
                HIP(hipMemcpyAsync(gpu, cpu, len, hipMemcpyHostToDevice, stream_));
            else
                HIP(hipMemcpyAsync(cpu, gpu, len, hipMemcpyDeviceToHost, stream_));
        };
        try {
            if (kept == kAssistantWindow) {
                submit(dev_base, stage, total_bytes);
            } else {
                for (size_t plane = 0; plane < kAssistantPlanes; ++plane) {
                    submit(dev_base + plane * kAssistantPlaneBytes,
                           stage + plane * plane_bytes, plane_bytes);
                }
            }
            HIP(hipStreamSynchronize(stream_));
        } catch (...) {
            (void)hipStreamSynchronize(stream_);
            throw;
        }
        if (!restore)
            std::memcpy(host_base, stage, total_bytes);
    }

  private:
    static constexpr size_t kFp16TokenBytes =
        WorkspacePlan::kKVHeads * WorkspacePlan::kHeadDim * sizeof(uint16_t); // 512 B

    static constexpr size_t plane_count(bool local) {
        return (local ? WorkspacePlan::kLocalLayers : WorkspacePlan::kGlobalLayers) * 2;
    }

    int slot_count(bool local) const { return local ? ws_.ring : ws_.capacity; }

    size_t token_bytes(bool local) const { return token_bytes_for(ws_.kv_mode, local); }

    static size_t token_bytes_for(KvMode kv_mode, bool local) {
        if (!local && kv_mode == KvMode::GlobalQ4)
            return kKvQ4BytesPerTokenKV; // 160 B
        if (!local && kv_mode != KvMode::Fp16)
            throw std::invalid_argument("unsupported KV mode");
        return kFp16TokenBytes;
    }

    static void validate_plan(const WorkspacePlan &ws) {
        if (ws.capacity < 0 || ws.ring < 0)
            throw std::invalid_argument("workspace capacity and ring must be non-negative");
        const size_t local_min = checked_mul(size_t(ws.ring), kFp16TokenBytes);
        const size_t global_min = checked_mul(size_t(ws.capacity), token_bytes_for(ws.kv_mode, false));
        if (ws.kv_local_per_layer_kv_bytes < local_min)
            throw std::invalid_argument("workspace local KV plane stride is too small");
        if (ws.kv_global_per_layer_kv_bytes < global_min)
            throw std::invalid_argument("workspace global KV plane stride is too small");
        const size_t local_total = checked_mul(plane_count(true), ws.kv_local_per_layer_kv_bytes);
        const size_t global_total = checked_mul(plane_count(false), ws.kv_global_per_layer_kv_bytes);
        if (ws.kv_local_bytes < local_total || ws.kv_global_bytes < global_total ||
            ws.kv_total_bytes < checked_add(ws.kv_local_bytes, ws.kv_global_bytes)) {
            throw std::invalid_argument("workspace KV buffer sizes are inconsistent");
        }
    }

    uint8_t *ensure_staging(size_t total_bytes) {
        const size_t want = std::min(total_bytes, kMaxStagingBytes);
        if (want > stage_bytes_) {
            if (stage_) {
                void *old = stage_;
                stage_ = nullptr;
                stage_bytes_ = 0;
                HIP(hipHostFree(old));
            }
            void *ptr = nullptr;
            HIP(hipHostMalloc(&ptr, want, hipHostMallocDefault));
            stage_ = ptr;
            stage_bytes_ = want;
        }
        return static_cast<uint8_t *>(stage_);
    }

    void *device_kv_ = nullptr;
    void *assistant_kv_ = nullptr;
    WorkspacePlan ws_{};
    hipStream_t stream_ = nullptr;
    void *stage_ = nullptr;
    size_t stage_bytes_ = 0;
};

} // namespace muse
