#pragma once
#include "device.hpp"
#include "session_cache.hpp"
#include "vram_pool.hpp"
#include "workspace.hpp"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#if defined(__linux__) || defined(__unix__)
#include <signal.h>
#include <pthread.h>
#endif
#include <stdexcept>
#include <thread>
#include <vector>

namespace muse {

struct KvBlockDesc {
    uint64_t buf_u4_off = 0;
    int32_t start = 0;
    int32_t count = 0;
};

struct KvBlockBatch {
    static constexpr size_t kMaxBlocks = 32;
    KvBlockDesc items[kMaxBlocks]{};
    int32_t count = 0;
    int32_t local = 0;
};

#ifdef __HIPCC__

// Scatter/gather flat per-block KV staging [block][plane][logical_tok][tok_bytes]
// <-> strided device KV [plane][slot][tok_bytes] in one launch per batch.
// Uses per-(plane, block) chunk rotation on the contiguous fast path to avoid HBM2
// partition camping across power-of-2 plane strides (~727 GB/s vs ~381 GB/s on MI50).
// Restore == true:  flat staging / L1 VRAM slab -> device KV.
// Restore == false: device KV -> flat staging / L1 VRAM slab.
template <bool Restore, uint32_t U4PerTok>
__launch_bounds__(256)
__global__ void kv_scatter_gather_planes_kernel(uint4 *__restrict__ dev_kv_u4,
                                                uint4 *__restrict__ flat_u4,
                                                size_t dev_plane_stride_u4, int slots,
                                                KvBlockBatch batch) {
    const int bi = int(blockIdx.x);
    const size_t plane = size_t(blockIdx.y);
    if (bi >= batch.count)
        return;

    const KvBlockDesc desc = batch.items[bi];
    const int cnt = desc.count;
    if (cnt <= 0)
        return;

    const int first_slot = batch.local ? (desc.start % slots) : desc.start;
    uint4 *dev_p = dev_kv_u4 + plane * dev_plane_stride_u4;
    uint4 *flat_p = flat_u4 + desc.buf_u4_off + plane * (size_t(cnt) * U4PerTok);
    const uint32_t tid = threadIdx.x;
    const uint32_t total = uint32_t(cnt) * U4PerTok;

    if (!batch.local || first_slot + cnt <= slots) {
        uint4 *dp = dev_p + size_t(first_slot) * U4PerTok;
        const uint32_t nchunks = (total + 255u) >> 8;
        const uint32_t rot =
            nchunks ? ((uint32_t(plane) * 7u + uint32_t(bi) * 13u) % nchunks) : 0u;
        for (uint32_t c = 0; c < nchunks; ++c) {
            uint32_t rc = c + rot;
            if (rc >= nchunks)
                rc -= nchunks;
            const uint32_t idx = (rc << 8) + tid;
            if (idx < total) {
                if constexpr (Restore)
                    dp[idx] = flat_p[idx];
                else
                    flat_p[idx] = dp[idx];
            }
        }
        return;
    }

    // Wrapped SWA ring: two contiguous segments.
    const uint32_t seg1 = uint32_t(slots - first_slot) * U4PerTok;
    uint4 *dp1 = dev_p + size_t(first_slot) * U4PerTok;
    for (uint32_t idx = tid; idx < seg1; idx += 256u) {
        if constexpr (Restore)
            dp1[idx] = flat_p[idx];
        else
            flat_p[idx] = dp1[idx];
    }
    const uint32_t seg2 = total - seg1;
    uint4 *fp2 = flat_p + seg1;
    for (uint32_t idx = tid; idx < seg2; idx += 256u) {
        if constexpr (Restore)
            dev_p[idx] = fp2[idx];
        else
            fp2[idx] = dev_p[idx];
    }
}

// Pack/unpack the active slice (kept <= kAssistantWindow tokens) of the 10-plane
// DFlash-2 BF16 assistant KV ring between strided device ring and flat staging/slab.
template <bool Restore>
__launch_bounds__(256)
__global__ void assistant_pack_unpack_planes_kernel(uint4 *__restrict__ ring_u4,
                                                    uint4 *__restrict__ flat_u4,
                                                    size_t ring_plane_stride_u4,
                                                    size_t kept_plane_u4) {
    const size_t plane = size_t(blockIdx.x);
    uint4 *rp = ring_u4 + plane * ring_plane_stride_u4;
    uint4 *fp = flat_u4 + plane * kept_plane_u4;
    for (size_t idx = size_t(threadIdx.x) + size_t(blockIdx.y) * 256u; idx < kept_plane_u4;
         idx += size_t(gridDim.y) * 256u) {
        if constexpr (Restore)
            rp[idx] = fp[idx];
        else
            fp[idx] = rp[idx];
    }
}

#endif // __HIPCC__

// Double-buffered coalesced PCIe DMA + GPU scatter/gather transfer helper for compact
// all-layer native KV blocks, optional L1 HBM2 VramSlab pool, and optional bounded
// pinned L2 host RAM pool (eliminates CPU memcpy on hot L2 restores/saves).
class KvTransfer {
  public:
    static constexpr size_t kPinnedChunkBytes = 64ULL << 20;  // 64 MiB device staging ceiling
    static constexpr size_t kDdioChunkBytes = 2ULL << 20;     // 2 MiB keeps Xeon DDIO L3 hot
    static constexpr size_t kBatchTargetBytes = 44ULL << 20;  // 44 MiB (2 local blocks)
    static constexpr size_t kMaxStagingBytes = 256ULL << 20;  // 256 MiB ceiling for single huge block
    static constexpr size_t kParallelCopyMinBytes = 4ULL << 20;
    static constexpr size_t kCopyThreads = 4;

    static constexpr size_t kAssistantPlanes = 5u * 2u; // 5 layers, K + V
    static constexpr int kAssistantWindow = 2048;
    static constexpr size_t kAssistantTokenBytes = 1024u * sizeof(uint16_t); // 2048 B
    static constexpr size_t kAssistantPlaneBytes = size_t(kAssistantWindow) * kAssistantTokenBytes;
    static constexpr size_t kAssistantTotalBytes = kAssistantPlanes * kAssistantPlaneBytes; // 40 MiB

    KvTransfer(void *device_kv, const WorkspacePlan &ws, hipStream_t stream,
               void *vram_cache = nullptr, size_t vram_cache_bytes = 0,
               float *device_logits = nullptr, size_t pinned_l2_cap_bytes = 0)
        : device_kv_(device_kv), ws_(ws), stream_(stream), vram_cache_(vram_cache),
          vram_cache_bytes_(vram_cache_bytes), device_logits_(device_logits),
          pinned_l2_cap_bytes_(pinned_l2_cap_bytes & ~size_t(4095u)) {
        validate_plan(ws_);
        if (vram_cache_ && vram_cache_bytes_ > 0)
            vram_alloc_ = std::make_shared<VramAllocator>(vram_cache_bytes_);
    }

    KvTransfer(const KvTransfer &) = delete;
    KvTransfer &operator=(const KvTransfer &) = delete;

    ~KvTransfer() {
        stop_workers();
        if (stream_)
            (void)hipStreamSynchronize(stream_);
        for (int i = 0; i < 2; ++i) {
            if (dma_done_[i])
                (void)hipEventDestroy(dma_done_[i]);
            if (pinned_[i])
                (void)hipHostFree(pinned_[i]);
        }
        if (d_stage_)
            (void)hipFree(d_stage_);
    }

    size_t vram_capacity() const { return vram_alloc_ ? vram_alloc_->capacity() : 0; }
    std::shared_ptr<SlabAllocator> vram_allocator() const { return vram_alloc_; }

    // Lazy bounded pinned L2 host RAM pool (up to pinned_l2_cap_bytes_).
    // Gracefully disables itself if hipHostMalloc fails.
    std::shared_ptr<PinnedHostPool> pinned_l2_pool() {
        if (pinned_l2_pool_)
            return pinned_l2_pool_;
        if (pinned_l2_cap_bytes_ == 0 || pinned_l2_init_failed_)
            return nullptr;
        void *ptr = nullptr;
        hipError_t err = hipHostMalloc(&ptr, pinned_l2_cap_bytes_, hipHostMallocDefault);
        if (err != hipSuccess || !ptr) {
            (void)hipGetLastError();
            pinned_l2_init_failed_ = true;
            pinned_l2_cap_bytes_ = 0;
            return nullptr;
        }
        auto pool = std::make_shared<PinnedHostPool>();
        pool->alloc = std::make_shared<SlabAllocator>(pinned_l2_cap_bytes_);
        pool->backing = std::shared_ptr<void>(ptr, [](void *p) {
            if (p)
                (void)hipHostFree(p);
        });
        pool->base = static_cast<uint8_t *>(ptr);
        pool->bytes = pinned_l2_cap_bytes_;
        pinned_l2_pool_ = pool;
        return pinned_l2_pool_;
    }

    uint8_t *pinned_l2_ptr(Slab slab) const {
        if (!pinned_l2_pool_)
            throw std::invalid_argument("invalid pinned L2 slab");
        return pinned_l2_pool_->ptr(slab);
    }

    bool is_pinned_host(const void *ptr) const {
        if (!pinned_l2_pool_ || !pinned_l2_pool_->base || !ptr)
            return false;
        const auto p = reinterpret_cast<uintptr_t>(ptr);
        const auto base = reinterpret_cast<uintptr_t>(pinned_l2_pool_->base);
        return p >= base && (p - base) < pinned_l2_pool_->bytes;
    }

    size_t logits_bytes() const { return device_logits_ ? size_t(vocab) * sizeof(float) : 0; }

    void copy_logits_device(VramSlab slab, bool restore, bool sync = false) {
        if (!device_logits_ || !vram_cache_)
            throw std::invalid_argument("device logits or L1 VRAM cache buffer is null");
        const size_t nbytes = size_t(vocab) * sizeof(float);
        if (!slab.valid() || slab.offset > vram_cache_bytes_ ||
            slab.bytes > vram_cache_bytes_ - slab.offset || nbytes > slab.bytes) {
            throw std::invalid_argument("invalid logits L1 VramSlab");
        }
        uint8_t *flat = static_cast<uint8_t *>(vram_cache_) + slab.offset;
        uint8_t *dst = restore ? reinterpret_cast<uint8_t *>(device_logits_) : flat;
        uint8_t *src = restore ? flat : reinterpret_cast<uint8_t *>(device_logits_);
        HIP(hipMemcpyAsync(dst, src, nbytes, hipMemcpyDeviceToDevice, stream_));
        if (sync)
            HIP(hipStreamSynchronize(stream_));
    }

    void copy_logits_to_host(float *host) {
        HIP(hipMemcpyAsync(host, device_logits_, logits_bytes(), hipMemcpyDeviceToHost, stream_));
        sync();
    }

    void demote_logits_to_host(VramSlab slab, void *host) {
        demote_vram_to_host(slab, host, size_t(vocab) * sizeof(float));
    }

    void sync() {
        if (stream_)
            HIP(hipStreamSynchronize(stream_));
    }

    size_t bytes(bool local, int count) const {
        const int slots = slot_count(local);
        if (count < 0 || count > slots)
            throw std::invalid_argument("KV transfer count out of range");
        return checked_mul(plane_count(local), checked_mul(size_t(count), token_bytes(local)));
    }

    void copy(bool local, int absolute_start, int count, void *host, bool restore) {
        if (count == 0)
            return;
        BlockTransferOp op{local, absolute_start, count, host};
        copy_blocks(std::span<const BlockTransferOp>(&op, 1), restore);
    }

    // Coalesced PCIe DMA across a batch of KV blocks.
    // - Pinned L2 blocks DMA directly between host pool and device staging (zero CPU memcpy).
    // - Pageable blocks stream through 2 MiB DDIO-sized pinned double buffers with 4-thread memcpy.
    void copy_blocks(std::span<const BlockTransferOp> ops, bool restore) {
        if (ops.empty())
            return;
        if (!device_kv_)
            throw std::invalid_argument("KV transfer device buffer is null");

        size_t max_single = 0;
        for (const auto &op : ops) {
            validate_block_range(op.local, op.start, op.count);
            if (op.count == 0)
                continue;
            if (!op.host)
                throw std::invalid_argument("KV transfer host buffer is null");
            size_t b = bytes(op.local, op.count);
            if (b > kMaxStagingBytes)
                throw std::invalid_argument("transfer exceeds staging limit");
            max_single = std::max(max_single, b);
        }
        if (max_single == 0)
            return;

        const size_t want_stage = std::min(kMaxStagingBytes, std::max(kPinnedChunkBytes, max_single));
        ensure_staging(want_stage);

        try {
            size_t idx = 0;
            while (idx < ops.size()) {
                if (ops[idx].count == 0) {
                    ++idx;
                    continue;
                }
                const bool local = ops[idx].local;
                const bool batch_pinned = is_pinned_host(ops[idx].host);
                const size_t tok_b = token_bytes(local);
                const size_t planes = plane_count(local);

                KvBlockBatch batch{};
                batch.local = local ? 1 : 0;
                size_t batch_bytes = 0;
                std::vector<BlockTransferOp> host_ops;
                host_ops.reserve(KvBlockBatch::kMaxBlocks);

                while (idx < ops.size() && batch.count < int32_t(KvBlockBatch::kMaxBlocks)) {
                    const auto &op = ops[idx];
                    if (op.count == 0) {
                        ++idx;
                        continue;
                    }
                    if (op.local != local || is_pinned_host(op.host) != batch_pinned)
                        break;
                    const size_t len = bytes(local, op.count);
                    if (batch.count > 0 &&
                        (batch_bytes + len > std::min(stage_bytes_, kBatchTargetBytes)))
                        break;
                    if (batch_bytes + len > stage_bytes_)
                        break;

                    KvBlockDesc &d = batch.items[batch.count++];
                    d.buf_u4_off = uint64_t(batch_bytes >> 4);
                    d.start = op.start;
                    d.count = op.count;
                    host_ops.push_back(op);
                    batch_bytes += len;
                    ++idx;
                }

                if (batch.count == 0)
                    throw std::runtime_error("KV batch failed to make progress");

                if (batch_pinned) {
                    // Direct zero-memcpy DMA between pinned L2 host pool and device staging.
                    if (restore) {
                        size_t off = 0;
                        for (int i = 0; i < batch.count; ++i) {
                            const size_t len = bytes(local, batch.items[i].count);
                            HIP(hipMemcpyAsync(static_cast<uint8_t *>(d_stage_) + off,
                                               host_ops[size_t(i)].host, len,
                                               hipMemcpyHostToDevice, stream_));
                            off += len;
                        }
                        launch_scatter_gather<true>(local, d_stage_, batch, planes, tok_b);
                    } else {
                        launch_scatter_gather<false>(local, d_stage_, batch, planes, tok_b);
                        size_t off = 0;
                        for (int i = 0; i < batch.count; ++i) {
                            const size_t len = bytes(local, batch.items[i].count);
                            HIP(hipMemcpyAsync(host_ops[size_t(i)].host,
                                               static_cast<uint8_t *>(d_stage_) + off, len,
                                               hipMemcpyDeviceToHost, stream_));
                            off += len;
                        }
                    }
                } else {
                    // Pageable fallback: 2 MiB DDIO-sized chunks keep Xeon L3 staging hot.
                    if (restore) {
                        size_t off = 0;
                        for (int i = 0; i < batch.count; ++i) {
                            const size_t len = bytes(local, batch.items[i].count);
                            copy_flat_device_host(static_cast<uint8_t *>(d_stage_) + off,
                                                  static_cast<uint8_t *>(host_ops[size_t(i)].host),
                                                  len, true, false);
                            off += len;
                        }
                        launch_scatter_gather<true>(local, d_stage_, batch, planes, tok_b);
                    } else {
                        launch_scatter_gather<false>(local, d_stage_, batch, planes, tok_b);
                        size_t off = 0;
                        for (int i = 0; i < batch.count; ++i) {
                            const size_t len = bytes(local, batch.items[i].count);
                            copy_flat_device_host(static_cast<uint8_t *>(d_stage_) + off,
                                                  static_cast<uint8_t *>(host_ops[size_t(i)].host),
                                                  len, false, false);
                            off += len;
                        }
                    }
                }
            }
            HIP(hipStreamSynchronize(stream_));
        } catch (...) {
            (void)hipStreamSynchronize(stream_);
            throw;
        }
    }

    // Pure HBM2 D2D transfer between active device KV and L1 VramSlab pool (zero PCIe).
    void copy_device_blocks(std::span<const DeviceBlockOp> ops, bool restore, bool sync = true) {
        if (ops.empty())
            return;
        if (!device_kv_ || !vram_cache_)
            throw std::invalid_argument("device KV or L1 VRAM cache buffer is null");

        size_t idx = 0;
        bool launched = false;
        try {
            while (idx < ops.size()) {
                if (ops[idx].count == 0) {
                    ++idx;
                    continue;
                }
                const bool local = ops[idx].local;
                const size_t tok_b = token_bytes(local);
                const size_t planes = plane_count(local);
                KvBlockBatch batch{};
                batch.local = local ? 1 : 0;

                while (idx < ops.size() && batch.count < int32_t(KvBlockBatch::kMaxBlocks)) {
                    const auto &op = ops[idx];
                    if (op.count == 0) {
                        ++idx;
                        continue;
                    }
                    if (op.local != local)
                        break;
                    validate_block_range(op.local, op.start, op.count);
                    const size_t need = bytes(local, op.count);
                    if (!op.slab.valid() || op.slab.offset > vram_cache_bytes_ ||
                        op.slab.bytes > vram_cache_bytes_ - op.slab.offset ||
                        need > op.slab.bytes || (op.slab.offset & 15u) != 0) {
                        throw std::invalid_argument("invalid L1 VramSlab in copy_device_blocks");
                    }
                    KvBlockDesc &d = batch.items[batch.count++];
                    d.buf_u4_off = uint64_t(op.slab.offset >> 4);
                    d.start = op.start;
                    d.count = op.count;
                    ++idx;
                }
                if (batch.count == 0)
                    continue;
                if (restore)
                    launch_scatter_gather<true>(local, vram_cache_, batch, planes, tok_b);
                else
                    launch_scatter_gather<false>(local, vram_cache_, batch, planes, tok_b);
                launched = true;
            }
            if (sync && launched)
                HIP(hipStreamSynchronize(stream_));
        } catch (...) {
            (void)hipStreamSynchronize(stream_);
            throw;
        }
    }

    // Demote a flat L1 VramSlab directly to L2 Host RAM (zero-memcpy if host is pinned L2).
    void demote_vram_to_host(VramSlab slab, void *host, size_t payload_bytes) {
        if (payload_bytes == 0)
            return;
        if (!vram_cache_ || !host || !slab.valid() || slab.offset > vram_cache_bytes_ ||
            slab.bytes > vram_cache_bytes_ - slab.offset || payload_bytes > slab.bytes) {
            throw std::invalid_argument("invalid demote_vram_to_host arguments");
        }
        uint8_t *src = static_cast<uint8_t *>(vram_cache_) + slab.offset;
        uint8_t *dst = static_cast<uint8_t *>(host);
        if (is_pinned_host(dst)) {
            HIP(hipMemcpyAsync(dst, src, payload_bytes, hipMemcpyDeviceToHost, stream_));
            HIP(hipStreamSynchronize(stream_));
            return;
        }
        copy_flat_device_host(src, dst, payload_bytes, false, true);
    }

    // Caller serializes access on stream_ and passes the active slot's base.
    void bind_target(void *device_kv) {
        if (!device_kv)
            throw std::invalid_argument("missing target KV");
        device_kv_ = device_kv;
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

        if (kept == kAssistantWindow) {
            copy_flat_device_host(static_cast<uint8_t *>(assistant_kv_),
                                  static_cast<uint8_t *>(host), total_bytes, restore, true);
            return;
        }
        ensure_staging(std::max(kPinnedChunkBytes, total_bytes));
        const size_t kept_u4 = plane_bytes >> 4;
        const unsigned blocks_y = unsigned(std::min<size_t>(16, (kept_u4 + 255) / 256));
        try {
            if (restore) {
                copy_flat_device_host(static_cast<uint8_t *>(d_stage_),
                                      static_cast<uint8_t *>(host), total_bytes, true, false);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(assistant_pack_unpack_planes_kernel<true>),
                                   dim3(unsigned(kAssistantPlanes), blocks_y), dim3(256), 0,
                                   stream_, static_cast<uint4 *>(assistant_kv_),
                                   static_cast<uint4 *>(d_stage_), kAssistantPlaneBytes >> 4,
                                   kept_u4);
                HIP(hipGetLastError());
                HIP(hipStreamSynchronize(stream_));
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(assistant_pack_unpack_planes_kernel<false>),
                                   dim3(unsigned(kAssistantPlanes), blocks_y), dim3(256), 0,
                                   stream_, static_cast<uint4 *>(assistant_kv_),
                                   static_cast<uint4 *>(d_stage_), kAssistantPlaneBytes >> 4,
                                   kept_u4);
                HIP(hipGetLastError());
                copy_flat_device_host(static_cast<uint8_t *>(d_stage_),
                                      static_cast<uint8_t *>(host), total_bytes, false, true);
            }
        } catch (...) {
            (void)hipStreamSynchronize(stream_);
            throw;
        }
    }

    // Pure HBM2 D2D transfer for the DFlash-2 assistant SWA-2048 BF16 ring (zero PCIe).
    void copy_assistant_device(int ctx_len, VramSlab slab, bool restore, bool sync = true) {
        if (ctx_len < 0)
            throw std::invalid_argument("assistant ctx_len must be non-negative");
        if (!assistant_kv_ || !vram_cache_)
            throw std::invalid_argument("assistant KV or L1 VRAM cache buffer is null");
        if (ctx_len == 0)
            return;
        const int kept = std::min(ctx_len, kAssistantWindow);
        const size_t plane_bytes = checked_mul(size_t(kept), kAssistantTokenBytes);
        const size_t total_bytes = checked_mul(kAssistantPlanes, plane_bytes);
        if (!slab.valid() || slab.offset > vram_cache_bytes_ ||
            slab.bytes > vram_cache_bytes_ - slab.offset || total_bytes > slab.bytes ||
            (slab.offset & 15u) != 0) {
            throw std::invalid_argument("invalid assistant L1 VramSlab");
        }
        uint8_t *flat = static_cast<uint8_t *>(vram_cache_) + slab.offset;
        try {
            if (kept == kAssistantWindow) {
                uint8_t *dst = restore ? static_cast<uint8_t *>(assistant_kv_) : flat;
                uint8_t *src = restore ? flat : static_cast<uint8_t *>(assistant_kv_);
                HIP(hipMemcpyAsync(dst, src, total_bytes, hipMemcpyDeviceToDevice, stream_));
            } else {
                const size_t kept_u4 = plane_bytes >> 4;
                const unsigned blocks_y = unsigned(std::min<size_t>(16, (kept_u4 + 255) / 256));
                if (restore) {
                    hipLaunchKernelGGL(HIP_KERNEL_NAME(assistant_pack_unpack_planes_kernel<true>),
                                       dim3(unsigned(kAssistantPlanes), blocks_y), dim3(256), 0,
                                       stream_, static_cast<uint4 *>(assistant_kv_),
                                       reinterpret_cast<uint4 *>(flat), kAssistantPlaneBytes >> 4,
                                       kept_u4);
                } else {
                    hipLaunchKernelGGL(HIP_KERNEL_NAME(assistant_pack_unpack_planes_kernel<false>),
                                       dim3(unsigned(kAssistantPlanes), blocks_y), dim3(256), 0,
                                       stream_, static_cast<uint4 *>(assistant_kv_),
                                       reinterpret_cast<uint4 *>(flat), kAssistantPlaneBytes >> 4,
                                       kept_u4);
                }
                HIP(hipGetLastError());
            }
            if (sync)
                HIP(hipStreamSynchronize(stream_));
        } catch (...) {
            (void)hipStreamSynchronize(stream_);
            throw;
        }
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

    void validate_block_range(bool local, int absolute_start, int count) const {
        const int slots = slot_count(local);
        if (absolute_start < 0 || count < 0 || absolute_start > ws_.capacity ||
            count > ws_.capacity - absolute_start || count > slots) {
            throw std::invalid_argument("KV transfer range out of bounds");
        }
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

    template <bool Restore>
    void launch_scatter_gather(bool local, void *flat_base, const KvBlockBatch &batch,
                               size_t planes, size_t tok_b) {
        const size_t base_off = local ? 0 : ws_.slot_local_bytes();
        const size_t dev_stride_b =
            local ? ws_.kv_local_per_layer_kv_bytes : ws_.kv_global_per_layer_kv_bytes;
        uint4 *dev_u4 = reinterpret_cast<uint4 *>(static_cast<uint8_t *>(device_kv_) + base_off);
        uint4 *flat_u4 = static_cast<uint4 *>(flat_base);
        const int slots = slot_count(local);
        const dim3 grid(unsigned(batch.count), unsigned(planes));
        if (tok_b == kFp16TokenBytes) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(kv_scatter_gather_planes_kernel<Restore, 32u>),
                               grid, dim3(256), 0, stream_, dev_u4, flat_u4, dev_stride_b >> 4,
                               slots, batch);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(kv_scatter_gather_planes_kernel<Restore, 10u>),
                               grid, dim3(256), 0, stream_, dev_u4, flat_u4, dev_stride_b >> 4,
                               slots, batch);
        }
        HIP(hipGetLastError());
    }

    // 2 MiB DDIO-sized pinned double-buffered host<->device copy for pageable buffers.
    void copy_flat_device_host(uint8_t *dev_ptr, uint8_t *host_ptr, size_t total_bytes,
                               bool restore, bool final_sync) {
        ensure_host_staging();
        const size_t chunk_cap = kDdioChunkBytes;
        int slot = 0;
        bool in_flight[2] = {false, false};
        size_t prev_off = 0, prev_len = 0;
        int prev_slot = -1;
        auto wait_slot = [&](int s) {
            if (in_flight[s]) {
                HIP(hipEventSynchronize(dma_done_[s]));
                in_flight[s] = false;
            }
        };
        try {
            for (size_t off = 0; off < total_bytes; off += chunk_cap) {
                const size_t len = std::min(chunk_cap, total_bytes - off);
                if (restore) {
                    wait_slot(slot);
                    run_single_copy(static_cast<uint8_t *>(pinned_[slot]), host_ptr + off, len);
                    HIP(hipMemcpyAsync(dev_ptr + off, pinned_[slot], len, hipMemcpyHostToDevice,
                                       stream_));
                    HIP(hipEventRecord(dma_done_[slot], stream_));
                    in_flight[slot] = true;
                } else {
                    wait_slot(slot);
                    HIP(hipMemcpyAsync(pinned_[slot], dev_ptr + off, len, hipMemcpyDeviceToHost,
                                       stream_));
                    HIP(hipEventRecord(dma_done_[slot], stream_));
                    in_flight[slot] = true;
                    if (prev_slot >= 0) {
                        wait_slot(prev_slot);
                        run_single_copy(host_ptr + prev_off,
                                        static_cast<const uint8_t *>(pinned_[prev_slot]), prev_len);
                    }
                    prev_off = off;
                    prev_len = len;
                    prev_slot = slot;
                }
                slot ^= 1;
            }
            if (!restore && prev_slot >= 0) {
                wait_slot(prev_slot);
                run_single_copy(host_ptr + prev_off,
                                static_cast<const uint8_t *>(pinned_[prev_slot]), prev_len);
            }
            if (final_sync)
                HIP(hipStreamSynchronize(stream_));
            else if (restore) {
                wait_slot(0);
                wait_slot(1);
            }
        } catch (...) {
            (void)hipStreamSynchronize(stream_);
            throw;
        }
    }

    void ensure_host_staging() {
        for (int i = 0; i < 2; ++i) {
            if (!dma_done_[i])
                HIP(hipEventCreateWithFlags(&dma_done_[i], hipEventDisableTiming));
            if (!pinned_[i])
                HIP(hipHostMalloc(&pinned_[i], kDdioChunkBytes, hipHostMallocDefault));
        }
    }

    void ensure_staging(size_t total_bytes) {
        const size_t want = (std::min(total_bytes, kMaxStagingBytes) + 4095u) & ~size_t(4095u);
        ensure_host_staging();
        if (want <= stage_bytes_)
            return;
        HIP(hipStreamSynchronize(stream_));
        if (d_stage_) {
            void *old = d_stage_;
            d_stage_ = nullptr;
            HIP(hipFree(old));
        }
        stage_bytes_ = 0;
        HIP(hipMalloc(&d_stage_, want));
        stage_bytes_ = want;
    }

    struct SliceTask {
        uint8_t *dst = nullptr;
        const uint8_t *src = nullptr;
        size_t len = 0;
    };

    void ensure_workers() {
        if (!workers_.empty())
            return;
        workers_.reserve(kCopyThreads);
        for (size_t i = 0; i < kCopyThreads; ++i) {
            workers_.emplace_back([this] {
#if defined(__linux__) || defined(__unix__)
                sigset_t sigusr1;
                sigemptyset(&sigusr1);
                sigaddset(&sigusr1, SIGUSR1);
                pthread_sigmask(SIG_BLOCK, &sigusr1, nullptr);
#endif
                uint64_t seen_gen = 0;
                for (;;) {
                    std::unique_lock<std::mutex> lk(pool_mu_);
                    pool_cv_.wait(lk, [&] { return pool_stop_ || pool_gen_ != seen_gen; });
                    if (pool_stop_)
                        return;
                    seen_gen = pool_gen_;
                    lk.unlock();
                    for (;;) {
                        size_t idx = next_task_.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= tasks_.size())
                            break;
                        const auto &t = tasks_[idx];
                        std::memcpy(t.dst, t.src, t.len);
                    }
                    if (done_workers_.fetch_add(1, std::memory_order_acq_rel) + 1 ==
                        workers_.size()) {
                        std::lock_guard<std::mutex> dlk(pool_mu_);
                        pool_done_cv_.notify_one();
                    }
                }
            });
        }
    }

    void stop_workers() {
        if (workers_.empty())
            return;
        {
            std::lock_guard<std::mutex> lk(pool_mu_);
            pool_stop_ = true;
            pool_cv_.notify_all();
        }
        for (auto &w : workers_)
            if (w.joinable())
                w.join();
        workers_.clear();
    }

    void run_single_copy(uint8_t *dst, const uint8_t *src, size_t len) {
        if (len < (512ULL << 10)) {
            std::memcpy(dst, src, len);
            return;
        }
        tasks_.clear();
        const size_t slice = (len + kCopyThreads - 1) / kCopyThreads;
        for (size_t off = 0; off < len; off += slice) {
            tasks_.push_back(SliceTask{dst + off, src + off, std::min(slice, len - off)});
        }
        if (tasks_.size() <= 1) {
            std::memcpy(dst, src, len);
            return;
        }
        ensure_workers();
        next_task_.store(0, std::memory_order_relaxed);
        done_workers_.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(pool_mu_);
            ++pool_gen_;
            pool_cv_.notify_all();
        }
        std::unique_lock<std::mutex> lk(pool_mu_);
        pool_done_cv_.wait(lk, [&] {
            return done_workers_.load(std::memory_order_acquire) == workers_.size();
        });
    }

    void *device_kv_ = nullptr;
    void *assistant_kv_ = nullptr;
    WorkspacePlan ws_{};
    hipStream_t stream_ = nullptr;
    void *vram_cache_ = nullptr;
    size_t vram_cache_bytes_ = 0;
    std::shared_ptr<VramAllocator> vram_alloc_;
    float *device_logits_ = nullptr;

    size_t pinned_l2_cap_bytes_ = 0;
    bool pinned_l2_init_failed_ = false;
    std::shared_ptr<PinnedHostPool> pinned_l2_pool_;

    void *pinned_[2] = {nullptr, nullptr};
    void *d_stage_ = nullptr;
    hipEvent_t dma_done_[2] = {nullptr, nullptr};
    size_t stage_bytes_ = 0;

    std::vector<std::thread> workers_;
    std::vector<SliceTask> tasks_;
    std::mutex pool_mu_;
    std::condition_variable pool_cv_;
    std::condition_variable pool_done_cv_;
    uint64_t pool_gen_ = 0;
    bool pool_stop_ = false;
    std::atomic<size_t> next_task_{0};
    std::atomic<size_t> done_workers_{0};
};

static_assert(KvTierPort<KvTransfer>);

} // namespace muse
