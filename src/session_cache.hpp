#pragma once
#include "prefix.hpp"
#include "vram_pool.hpp"
#include <algorithm>
#include <atomic>
#include <concepts>
#include <list>
#include <memory>
#include <span>
#include <tuple>
#include <unordered_map>
#include <vector>

#ifdef MUSE_LZ4
// Stable C ABI, also usable on ROCm hosts with only the runtime package.
extern "C" int LZ4_compress_default(const char *, char *, int, int);
extern "C" int LZ4_decompress_safe(const char *, char *, int, int);
#endif
namespace muse {

// Explicit residency for logits and DFlash assistant KV rings across save/restore seams.
enum class PayloadResidency { None, Host, DeviceResident };

// Single explicit L1 HBM2 / L2 Host RAM transfer seam replacing 6 if-constexpr probes.
template <class T>
concept KvTierPort =
    requires(T &t, bool local, int start, int count, int ctx, void *host, float *fhost,
             size_t nbytes, Slab slab, std::span<const BlockTransferOp> ops,
             std::span<const DeviceBlockOp> dops) {
        { t.bytes(local, count) } -> std::convertible_to<size_t>;
        t.copy(local, start, count, host, false);
        t.copy_blocks(ops, false);
        { t.vram_capacity() } -> std::convertible_to<size_t>;
        { t.vram_allocator() } -> std::convertible_to<std::shared_ptr<SlabAllocator>>;
        t.copy_device_blocks(dops, false, true);
        t.demote_vram_to_host(slab, host, nbytes);
        { t.pinned_l2_pool() } -> std::convertible_to<std::shared_ptr<PinnedHostPool>>;
        { t.logits_bytes() } -> std::convertible_to<size_t>;
        t.copy_logits_device(slab, false, true);
        t.demote_logits_to_host(slab, host);
        t.copy_logits_to_host(fhost);
        { t.has_assistant() } -> std::convertible_to<bool>;
        { t.assistant_bytes(ctx) } -> std::convertible_to<size_t>;
        t.copy_assistant(ctx, host, false);
        t.copy_assistant_device(ctx, slab, false, true);
        t.sync();
    };

// Single GPU worker. A checkpoint owns references to immutable native blocks stored in
// either L1 HBM2 Slab pool or L2 Host DDR4 RAM (preferring bounded pinned L2 slabs for
// zero-memcpy PCIe DMA, with automatic fallback to pageable std::vector and LRU demotion
// L1 -> L2 / promotion L2 -> L1 on restore).
class SessionCache {
  public:
    struct State {
        PrefixState prefix;
        std::vector<float> logits;
        uint64_t rng = 0;
        uint64_t seed = 0;
        bool initialized = false;
        int assistant_ctx_len = 0;
        std::string assistant_revision;
        std::vector<uint8_t> assistant_kv;
        PayloadResidency logits_residency = PayloadResidency::None;
        PayloadResidency assistant_residency = PayloadResidency::None;
    };

  private:
    struct Block {
        bool local = false;
        int start = 0, count = 0;
        std::vector<uint8_t> data;
        size_t raw_bytes = 0;
        Slab vram{};
        std::shared_ptr<SlabAllocator> vram_alloc;
        Slab pinned_l2{};
        std::shared_ptr<PinnedHostPool> pinned_l2_pool;
        bool published = false, compressed = false;

        Block() = default;
        Block(const Block &) = delete;
        Block &operator=(const Block &) = delete;
        ~Block() {
            if (vram.valid() && vram_alloc)
                vram_alloc->free(vram);
            if (pinned_l2.valid() && pinned_l2_pool && pinned_l2_pool->alloc)
                pinned_l2_pool->alloc->free(pinned_l2);
        }

        bool in_vram() const { return vram.valid() && vram_alloc != nullptr; }
        bool in_pinned_l2() const {
            return pinned_l2.valid() && pinned_l2_pool != nullptr &&
                   pinned_l2_pool->alloc != nullptr;
        }
        uint8_t *host_ptr() {
            return in_pinned_l2() ? pinned_l2_pool->ptr(pinned_l2) : data.data();
        }
        size_t host_payload_cap() const {
            return in_pinned_l2() ? pinned_l2.bytes : data.capacity();
        }
        size_t ram_charge() const { return host_payload_cap() + sizeof(Block) + 96; }
        size_t charge() const { return ram_charge(); }
    };
    struct Checkpoint {
        std::string workspace, session;
        PrefixKey key;
        State state;
        std::vector<std::shared_ptr<Block>> blocks;
        uint64_t seq = 0;
        size_t metadata = 0;
        Slab assistant_vram{};
        std::shared_ptr<SlabAllocator> assistant_vram_alloc;
        size_t assistant_raw_bytes = 0;
        Slab logits_vram{};
        std::shared_ptr<SlabAllocator> logits_vram_alloc;

        Checkpoint(std::string ws, std::string sess, PrefixKey k, State st,
                   std::vector<std::shared_ptr<Block>> blks, uint64_t sq, size_t meta)
            : workspace(std::move(ws)), session(std::move(sess)), key(std::move(k)),
              state(std::move(st)), blocks(std::move(blks)), seq(sq), metadata(meta) {}
        Checkpoint(const Checkpoint &) = delete;
        Checkpoint &operator=(const Checkpoint &) = delete;
        Checkpoint &operator=(Checkpoint &&) = delete;
        Checkpoint(Checkpoint &&o) noexcept
            : workspace(std::move(o.workspace)), session(std::move(o.session)),
              key(std::move(o.key)), state(std::move(o.state)), blocks(std::move(o.blocks)),
              seq(o.seq), metadata(o.metadata), assistant_vram(o.assistant_vram),
              assistant_vram_alloc(std::move(o.assistant_vram_alloc)),
              assistant_raw_bytes(o.assistant_raw_bytes), logits_vram(o.logits_vram),
              logits_vram_alloc(std::move(o.logits_vram_alloc)) {
            o.assistant_vram = {};
            o.assistant_raw_bytes = 0;
            o.logits_vram = {};
        }
        ~Checkpoint() {
            if (assistant_vram.valid() && assistant_vram_alloc)
                assistant_vram_alloc->free(assistant_vram);
            if (logits_vram.valid() && logits_vram_alloc)
                logits_vram_alloc->free(logits_vram);
        }

        bool assistant_in_vram() const {
            return assistant_vram.valid() && assistant_vram_alloc != nullptr;
        }
        bool logits_in_vram() const { return logits_vram.valid() && logits_vram_alloc != nullptr; }
        bool same_session(const Checkpoint &other) const {
            return workspace == other.workspace && session == other.session;
        }
    };
    struct RadixNode {
        std::vector<int> edge;
        std::unordered_map<int, std::unique_ptr<RadixNode>> children;
        std::vector<Checkpoint *> checkpoints;
    };
    std::unordered_map<std::string, std::unique_ptr<RadixNode>> roots_;
    std::list<Checkpoint> entries;
    size_t budget, used_ = 0, evictions_ = 0;
    size_t vram_hits_ = 0, ram_hits_ = 0, demotions_ = 0;
    std::shared_ptr<SlabAllocator> last_vram_alloc_;
    int max_sessions, block_tokens, min_tokens, max_checkpoints_per_session;
    bool compress;
    uint64_t sequence = 0;

    using Iter = std::list<Checkpoint>::iterator;
    Iter remove(Iter it, bool eviction = false) {
        radix_remove(&*it);
        used_ -= it->metadata;
        for (auto &b : it->blocks)
            if (b && b.use_count() == 1)
                used_ -= b->ram_charge();
        evictions_ += eviction;
        return entries.erase(it);
    }
    // Last complete forward with the same token IDs and arithmetic schedule.
    static int common(const PrefixState &a, const PrefixState &b) {
        int n = 0;
        for (size_t i = 0; i < std::min(a.schedule().size(), b.schedule().size()); ++i) {
            int count = a.schedule()[i];
            if (count != b.schedule()[i] ||
                !std::equal(a.ids().begin() + n, a.ids().begin() + n + count,
                            b.ids().begin() + n))
                break;
            n += count;
        }
        return n;
    }

    void maybe_compress_block(Block &b) {
#ifdef MUSE_LZ4
        constexpr size_t kLz4MaxInput = 0x7E000000u;
        if (compress && !b.compressed && !b.in_pinned_l2() && b.data.size() > 128 &&
            b.data.size() <= kLz4MaxInput) {
            int nbytes = int(b.data.size());
            std::vector<uint8_t> tmp(nbytes - nbytes / 20);
            int packed = LZ4_compress_default(reinterpret_cast<const char *>(b.data.data()),
                                              reinterpret_cast<char *>(tmp.data()), nbytes,
                                              int(tmp.size()));
            if (packed > 0) {
                std::vector<uint8_t>(tmp.begin(), tmp.begin() + packed).swap(b.data);
                b.compressed = true;
            }
        }
#else
        (void)b;
#endif
    }

    template <KvTierPort Transfer>
    size_t alloc_host_storage(Block &b, Transfer &t) {
        if (!compress) {
            auto pool = t.pinned_l2_pool();
            Slab pslab{};
            if (pool && pool->alloc && pool->alloc->alloc(b.raw_bytes, pslab)) {
                b.pinned_l2 = pslab;
                b.pinned_l2_pool = std::move(pool);
                return pslab.bytes;
            }
        }
        b.data.resize(b.raw_bytes);
        return b.data.capacity();
    }

    static bool ptr_in_list(const std::vector<std::shared_ptr<Block>> &pinned, const Block *ptr) {
        for (const auto &p : pinned)
            if (p.get() == ptr)
                return true;
        return false;
    }

    static size_t aligned_payload_bytes(size_t raw) {
        constexpr size_t mask = SlabAllocator::kAlign - 1;
        if (raw > (size_t(-1) - mask))
            return raw;
        return (raw + mask) & ~mask;
    }

    bool evict_l2_until(size_t required_ram, const Checkpoint *pinned_cp,
                        const Checkpoint *skip_cp = nullptr) {
        while (used_ + required_ram > budget) {
            bool evicted = false;
            for (auto it = entries.end(); it != entries.begin();) {
                --it;
                if (&*it == pinned_cp || &*it == skip_cp)
                    continue;
                remove(it, true);
                evicted = true;
                break;
            }
            if (!evicted)
                break;
        }
        return used_ + required_ram <= budget;
    }

    // Ensure a Slab of `need_bytes` can be allocated from `alloc`, demoting oldest L1
    // blocks/logits/assistant rings to L2 Host RAM (or evicting LRU entries if L2 cannot fit them).
    template <KvTierPort Transfer>
    bool alloc_vram_with_demote(size_t need_bytes, Slab &out, Transfer &t,
                                const std::vector<std::shared_ptr<Block>> &pinned_blocks,
                                const Checkpoint *pinned_cp, size_t extra_ram_reserved) {
        auto alloc = t.vram_allocator();
        if (!alloc || need_bytes == 0 || need_bytes > alloc->capacity())
            return false;
        last_vram_alloc_ = alloc;
        if (alloc->alloc(need_bytes, out))
            return true;

        while (!entries.empty()) {
            bool progressed = false;
            for (auto it = entries.end(); it != entries.begin();) {
                --it;
                if (&*it == pinned_cp)
                    continue;
                if (budget == 0) {
                    remove(it, true);
                    progressed = true;
                    break;
                }
                if (it->logits_in_vram()) {
                    const size_t raw = t.logits_bytes();
                    if (!evict_l2_until(extra_ram_reserved + raw, pinned_cp, &*it)) {
                        remove(it, true);
                        progressed = true;
                        break;
                    }
                    std::vector<float> tmp(raw / sizeof(float));
                    t.demote_logits_to_host(it->logits_vram, tmp.data());
                    const size_t old_meta = it->metadata;
                    it->state.logits = std::move(tmp);
                    it->state.logits_residency = PayloadResidency::Host;
                    it->metadata += it->state.logits.capacity() * sizeof(float);
                    used_ += (it->metadata - old_meta);
                    it->logits_vram_alloc->free(it->logits_vram);
                    it->logits_vram = {};
                    it->logits_vram_alloc.reset();
                    ++demotions_;
                    progressed = true;
                    if (alloc->alloc(need_bytes, out))
                        return true;
                }
                if (it->assistant_in_vram()) {
                    const size_t raw = it->assistant_raw_bytes;
                    if (!evict_l2_until(extra_ram_reserved + raw, pinned_cp, &*it)) {
                        remove(it, true);
                        progressed = true;
                        break;
                    }
                    std::vector<uint8_t> tmp(raw);
                    t.demote_vram_to_host(it->assistant_vram, tmp.data(), raw);
                    const size_t old_meta = it->metadata;
                    it->state.assistant_kv = std::move(tmp);
                    it->state.assistant_residency = PayloadResidency::Host;
                    it->metadata += it->state.assistant_kv.capacity();
                    used_ += (it->metadata - old_meta);
                    it->assistant_vram_alloc->free(it->assistant_vram);
                    it->assistant_vram = {};
                    it->assistant_vram_alloc.reset();
                    it->assistant_raw_bytes = 0;
                    ++demotions_;
                    progressed = true;
                    if (alloc->alloc(need_bytes, out))
                        return true;
                }
                bool removed_it = false;
                for (auto &b : it->blocks) {
                    if (!b || !b->in_vram() || ptr_in_list(pinned_blocks, b.get()))
                        continue;
                    const size_t raw = b->raw_bytes;
                    const size_t old_cap = b->host_payload_cap();
                    const size_t need_host = aligned_payload_bytes(raw);
                    if (!evict_l2_until(extra_ram_reserved + need_host, pinned_cp, &*it)) {
                        remove(it, true);
                        progressed = true;
                        removed_it = true;
                        break;
                    }
                    struct StagedHost {
                        Slab pinned{};
                        std::shared_ptr<PinnedHostPool> pool;
                        std::vector<uint8_t> vec;
                        ~StagedHost() {
                            if (pinned.valid() && pool && pool->alloc)
                                pool->alloc->free(pinned);
                        }
                        uint8_t *ptr() {
                            return (pinned.valid() && pool) ? pool->ptr(pinned) : vec.data();
                        }
                    } staged;
                    if (!compress) {
                        auto pool = t.pinned_l2_pool();
                        Slab pslab{};
                        if (pool && pool->alloc && pool->alloc->alloc(raw, pslab)) {
                            staged.pinned = pslab;
                            staged.pool = std::move(pool);
                        }
                    }
                    if (!staged.pinned.valid())
                        staged.vec.resize(raw);
                    t.demote_vram_to_host(b->vram, staged.ptr(), raw);
                    if (staged.pinned.valid()) {
                        b->pinned_l2 = staged.pinned;
                        b->pinned_l2_pool = std::move(staged.pool);
                        staged.pinned = {};
                    } else {
                        b->data = std::move(staged.vec);
                    }
                    maybe_compress_block(*b);
                    b->vram_alloc->free(b->vram);
                    b->vram = {};
                    b->vram_alloc.reset();
                    used_ += (b->host_payload_cap() - old_cap);
                    ++demotions_;
                    progressed = true;
                    if (alloc->alloc(need_bytes, out))
                        return true;
                }
                if (removed_it || progressed)
                    break;
            }
            if (alloc->alloc(need_bytes, out))
                return true;
            if (!progressed)
                break;
        }
        return false;
    }

  public:
    SessionCache(size_t bytes, int sessions, int block, int minimum, bool lz4 = false,
                 size_t vram_bytes = 0, int max_cp_per_session = 4)
        : budget(bytes), max_sessions(sessions), block_tokens(block),
          min_tokens(minimum), max_checkpoints_per_session(max_cp_per_session), compress(lz4) {
        (void)vram_bytes;
#ifndef MUSE_LZ4
        if (compress)
            throw std::invalid_argument("LZ4 unavailable in this build");
#endif
        if (sessions < 1 || block < 1 || minimum < 0 || max_cp_per_session < 1)
            throw std::invalid_argument("invalid cache parameters");
    }
    size_t used() const { return used_; }
    size_t vram_used() const { return last_vram_alloc_ ? last_vram_alloc_->used() : 0; }
    size_t vram_hits() const { return vram_hits_; }
    size_t ram_hits() const { return ram_hits_; }
    size_t demotions() const { return demotions_; }
    size_t evictions() const { return evictions_; }
    void clear(std::string ws = "", std::string session = "") {
        for (auto it = entries.begin(); it != entries.end();)
            if ((ws.empty() || ws == it->workspace) && (session.empty() || session == it->session))
                it = remove(it);
            else
                ++it;
    }

    template <KvTierPort Transfer>
    void save(std::string ws, std::string session, PrefixKey key, State state, Transfer &t) {
        key.validate();
        int n = state.prefix.position();
        const size_t eff_vram_cap = t.vram_capacity();
        if (eff_vram_cap > 0)
            last_vram_alloc_ = t.vram_allocator();
        if ((!budget && !eff_vram_cap) || !n || n < min_tokens)
            return;

        Checkpoint cp(ws, session, key, std::move(state), {}, ++sequence, 0);
        const auto &prefix = cp.state.prefix;
        size_t strings = key.model_revision.size() + key.tokenizer_hash.size() +
                         key.kv_layout.size() + key.arithmetic.size();
        if (key.adapter)
            strings += key.adapter->revision.size() + key.adapter->sha256.size() +
                       key.adapter->implementation.size();
        cp.metadata = sizeof(Checkpoint) + 2048 + 4 * (strings + ws.size() + session.size()) +
                      sizeof(int) * (prefix.ids().capacity() + prefix.schedule().capacity() + 2 * n) +
                      sizeof(float) * cp.state.logits.capacity() +
                      cp.state.assistant_revision.size() + cp.state.assistant_kv.capacity();
        int local_start = std::max(0, n - window);
        size_t slots =
            (n - 1) / block_tokens + 1 + (n - 1) / block_tokens - local_start / block_tokens + 1;
        cp.metadata += slots * sizeof(std::shared_ptr<Block>);

        size_t assistant_need = 0;
        bool want_assistant_vram = false;
        if (eff_vram_cap > 0 && t.has_assistant() && cp.state.assistant_ctx_len > 0 &&
            cp.state.assistant_residency == PayloadResidency::DeviceResident) {
            assistant_need = t.assistant_bytes(cp.state.assistant_ctx_len);
            want_assistant_vram = assistant_need > 0;
        }
        size_t logits_need = 0;
        bool want_logits_vram = false;
        if (eff_vram_cap > 0 && prefix.has_logits() &&
            cp.state.logits_residency == PayloadResidency::DeviceResident) {
            logits_need = t.logits_bytes();
            want_logits_vram = logits_need > 0;
        }

        const size_t base_kv_need = t.bytes(false, n) + t.bytes(true, n - local_start);
        const size_t total_kv_need = base_kv_need + assistant_need + logits_need;
        const size_t meta_overhead = cp.metadata + slots * (sizeof(Block) + 96);
        if (eff_vram_cap == 0) {
            if (meta_overhead > budget || meta_overhead + total_kv_need > budget)
                return;
        } else {
            if (budget > 0 && meta_overhead > budget)
                return;
            if (base_kv_need > budget + eff_vram_cap)
                return;
        }

        cp.blocks.resize(slots);
        size_t globals = (n - 1) / block_tokens + 1;
        for (auto &old : entries) {
            if (old.workspace != ws || old.key != key)
                continue;
            int end = common(prefix, old.state.prefix);
            for (auto &b : old.blocks) {
                if (b->start + b->count > end || (b->local && b->start < local_start))
                    continue;
                int index = b->start / block_tokens;
                if (b->start != std::max(index * block_tokens, b->local ? local_start : 0) ||
                    b->start + b->count != std::min(n, (index + 1) * block_tokens))
                    continue;
                const size_t slot =
                    b->local ? globals + index - local_start / block_tokens : index;
                if (!cp.blocks[slot] || (!cp.blocks[slot]->in_vram() && b->in_vram()))
                    cp.blocks[slot] = b;
            }
        }

        size_t added_ram = cp.metadata;
        std::vector<std::shared_ptr<Block>> new_blocks;
        new_blocks.reserve(slots);
        for (size_t i = 0; i < slots; ++i) {
            if (cp.blocks[i])
                continue;
            bool local = i >= globals;
            int base = int(local ? i - globals + local_start / block_tokens : i) * block_tokens;
            int pos = std::max(base, local ? local_start : 0);
            int count = std::min(n, base + block_tokens) - pos;
            auto blk = std::make_shared<Block>();
            blk->local = local;
            blk->start = pos;
            blk->count = count;
            blk->raw_bytes = t.bytes(local, count);
            cp.blocks[i] = blk;
            new_blocks.push_back(blk);
            added_ram += blk->ram_charge();
        }

        if (eff_vram_cap == 0) {
            size_t new_payload = 0;
            for (auto &b : new_blocks)
                new_payload += aligned_payload_bytes(b->raw_bytes);
            if (added_ram + new_payload > budget)
                return;
            while (used_ + added_ram + new_payload > budget && !entries.empty())
                remove(std::prev(entries.end()), true);
            if (used_ + added_ram + new_payload > budget) {
                for (auto &pb : cp.blocks)
                    if (pb && pb.use_count() == 1 && pb->published)
                        used_ -= pb->ram_charge();
                return;
            }
        } else if (budget > 0) {
            while (used_ + added_ram > budget && !entries.empty())
                remove(std::prev(entries.end()), true);
            if (used_ + added_ram > budget) {
                for (auto &pb : cp.blocks)
                    if (pb && pb.use_count() == 1 && pb->published)
                        used_ -= pb->ram_charge();
                return;
            }
        }

        std::vector<BlockTransferOp> ram_ops;
        std::vector<std::shared_ptr<Block>> ram_blocks;
        std::vector<DeviceBlockOp> vram_ops;
        std::vector<std::shared_ptr<Block>> vram_blocks;

        try {
            if (eff_vram_cap > 0) {
                auto alloc = t.vram_allocator();
                size_t pending_ram_bytes = 0;
                for (auto &b : new_blocks) {
                    Slab slab{};
                    if (alloc_vram_with_demote(b->raw_bytes, slab, t, cp.blocks, &cp,
                                               added_ram + pending_ram_bytes)) {
                        b->vram = slab;
                        b->vram_alloc = alloc;
                        vram_ops.push_back(DeviceBlockOp{b->local, b->start, b->count, slab});
                        vram_blocks.push_back(b);
                    } else {
                        const size_t need_host = aligned_payload_bytes(b->raw_bytes);
                        if (budget == 0 ||
                            !evict_l2_until(added_ram + pending_ram_bytes + need_host, &cp)) {
                            for (auto &pb : cp.blocks)
                                if (pb && pb.use_count() == 1 && pb->published)
                                    used_ -= pb->ram_charge();
                            return;
                        }
                        pending_ram_bytes += alloc_host_storage(*b, t);
                        ram_ops.push_back(
                            BlockTransferOp{b->local, b->start, b->count, b->host_ptr()});
                        ram_blocks.push_back(b);
                    }
                }
                if (!vram_ops.empty())
                    t.copy_device_blocks(vram_ops, false, true);
                if (!ram_ops.empty()) {
                    t.copy_blocks(ram_ops, false);
                    for (auto &b : ram_blocks) {
                        size_t before_cap = b->host_payload_cap();
                        maybe_compress_block(*b);
                        pending_ram_bytes -= (before_cap - b->host_payload_cap());
                    }
                }
                added_ram += pending_ram_bytes;
            } else {
                for (auto &b : new_blocks) {
                    (void)alloc_host_storage(*b, t);
                    ram_ops.push_back(BlockTransferOp{b->local, b->start, b->count, b->host_ptr()});
                    ram_blocks.push_back(b);
                }
                if (!ram_ops.empty())
                    t.copy_blocks(ram_ops, false);
                for (auto &b : ram_blocks) {
                    maybe_compress_block(*b);
                    added_ram += b->host_payload_cap();
                }
            }

            if (want_logits_vram) {
                Slab lslab{};
                if (alloc_vram_with_demote(logits_need, lslab, t, cp.blocks, &cp, added_ram)) {
                    cp.logits_vram = lslab;
                    cp.logits_vram_alloc = t.vram_allocator();
                    t.copy_logits_device(lslab, false, true);
                    cp.state.logits_residency = PayloadResidency::DeviceResident;
                } else if (budget > 0 && evict_l2_until(added_ram + logits_need, &cp)) {
                    cp.state.logits.resize(logits_need / sizeof(float));
                    t.copy_logits_to_host(cp.state.logits.data());
                    cp.state.logits_residency = PayloadResidency::Host;
                    cp.metadata += cp.state.logits.capacity() * sizeof(float);
                    added_ram += cp.state.logits.capacity() * sizeof(float);
                } else {
                    cp.state.prefix.discard_logits();
                    cp.state.logits_residency = PayloadResidency::None;
                }
            }

            if (want_assistant_vram) {
                Slab aslab{};
                if (alloc_vram_with_demote(assistant_need, aslab, t, cp.blocks, &cp, added_ram)) {
                    cp.assistant_vram = aslab;
                    cp.assistant_vram_alloc = t.vram_allocator();
                    cp.assistant_raw_bytes = assistant_need;
                    t.copy_assistant_device(cp.state.assistant_ctx_len, aslab, false, true);
                    cp.state.assistant_residency = PayloadResidency::DeviceResident;
                } else if (budget > 0 && evict_l2_until(added_ram + assistant_need, &cp)) {
                    cp.state.assistant_kv.resize(assistant_need);
                    t.copy_assistant(cp.state.assistant_ctx_len, cp.state.assistant_kv.data(),
                                     false);
                    cp.state.assistant_residency = PayloadResidency::Host;
                    cp.metadata += cp.state.assistant_kv.capacity();
                    added_ram += cp.state.assistant_kv.capacity();
                } else {
                    cp.state.assistant_ctx_len = 0;
                    cp.state.assistant_revision.clear();
                    cp.state.assistant_residency = PayloadResidency::None;
                }
            }
        } catch (...) {
            for (auto &b : cp.blocks)
                if (b && b.use_count() == 1 && b->published)
                    used_ -= b->ram_charge();
            throw;
        }

        for (auto &b : cp.blocks)
            b->published = true;
        used_ += added_ram;
        for (auto it = entries.begin(); it != entries.end(); ++it)
            if (it->same_session(cp) && it->key == key && it->state.prefix.ids() == prefix.ids() &&
                it->state.prefix.schedule() == prefix.schedule()) {
                remove(it);
                break;
            }
        entries.push_front(std::move(cp));
        radix_insert(&entries.front());
        int session_cps = 0;
        for (auto it = entries.begin(); it != entries.end();) {
            if (it->same_session(entries.front())) {
                if (++session_cps > max_checkpoints_per_session) {
                    it = remove(it, false);
                    continue;
                }
            }
            ++it;
        }
        std::vector<const Checkpoint *> sessions;
        for (auto it = entries.begin(); it != entries.end();) {
            if (std::none_of(sessions.begin(), sessions.end(),
                             [&](auto s) { return s->same_session(*it); })) {
                if (int(sessions.size()) == max_sessions) {
                    it = remove(it, true);
                    continue;
                }
                sessions.push_back(&*it);
            }
            ++it;
        }
    }

    int matched(const std::string &ws, const PrefixKey &key, std::span<const int> prompt) const {
        auto hit = find_longest_prefix(ws, key, prompt);
        return hit ? hit->state.prefix.position() : 0;
    }

    template <KvTierPort Transfer>
    std::optional<State> restore(std::string ws, PrefixKey key, std::span<const int> prompt,
                                 Transfer &t, const std::string &session = "") {
        key.validate();
        auto best = find_longest_prefix(ws, key, prompt, session);
        if (!best)
            return {};
        auto it =
            std::find_if(entries.begin(), entries.end(), [&](auto &cp) { return &cp == best; });

        std::vector<DeviceBlockOp> vram_ops;
        std::vector<BlockTransferOp> ram_ops;
        std::vector<std::shared_ptr<Block>> ram_blocks;
        std::vector<std::vector<uint8_t>> decompressed;
        bool any_from_ram = false;
        bool async_gpu_pending = false;

        try {
            for (auto &b : best->blocks) {
                if (b->in_vram()) {
                    vram_ops.push_back(DeviceBlockOp{b->local, b->start, b->count, b->vram});
                    continue;
                }
                any_from_ram = true;
                void *data = b->host_ptr();
#ifdef MUSE_LZ4
                if (b->compressed) {
                    decompressed.emplace_back(t.bytes(b->local, b->count));
                    auto &scratch = decompressed.back();
                    int nbytes = LZ4_decompress_safe(reinterpret_cast<const char *>(data),
                                                     reinterpret_cast<char *>(scratch.data()),
                                                     int(b->data.size()), int(scratch.size()));
                    if (nbytes != int(scratch.size()))
                        throw std::runtime_error("invalid LZ4 block");
                    data = scratch.data();
                }
#endif
                ram_ops.push_back(BlockTransferOp{b->local, b->start, b->count, data});
                ram_blocks.push_back(b);
            }

            if (best->logits_in_vram()) {
                t.copy_logits_device(best->logits_vram, true);
                async_gpu_pending = true;
            }
            if (best->assistant_in_vram() && t.has_assistant()) {
                t.copy_assistant_device(best->state.assistant_ctx_len, best->assistant_vram, true,
                                        false);
                async_gpu_pending = true;
            }
            if (!vram_ops.empty()) {
                t.copy_device_blocks(vram_ops, true, false);
                async_gpu_pending = true;
            }
            if (!ram_ops.empty()) {
                t.copy_blocks(ram_ops, true);
                async_gpu_pending = false;
            }

            if (!ram_blocks.empty() && t.vram_capacity() > 0) {
                auto alloc = t.vram_allocator();
                std::vector<DeviceBlockOp> promo_ops;
                std::vector<std::shared_ptr<Block>> promo_blocks;
                promo_ops.reserve(ram_blocks.size());
                promo_blocks.reserve(ram_blocks.size());
                // Shared blocks must remain host-backed until the entire D2D batch succeeds.
                try {
                    for (auto &b : ram_blocks) {
                        Slab slab{};
                        if (!alloc_vram_with_demote(b->raw_bytes, slab, t, best->blocks, best, 0))
                            break;
                        promo_ops.push_back({b->local, b->start, b->count, slab});
                        promo_blocks.push_back(b);
                    }
                    if (!promo_ops.empty()) {
                        t.copy_device_blocks(promo_ops, false, true);
                        async_gpu_pending = false;
                    }
                } catch (...) {
                    for (const auto &op : promo_ops)
                        alloc->free(op.slab);
                    throw;
                }
                for (size_t i = 0; i < promo_blocks.size(); ++i) {
                    auto &b = promo_blocks[i];
                    b->vram = promo_ops[i].slab;
                    b->vram_alloc = alloc;
                    size_t freed_cap = b->host_payload_cap();
                    if (b->in_pinned_l2()) {
                        b->pinned_l2_pool->alloc->free(b->pinned_l2);
                        b->pinned_l2 = {};
                        b->pinned_l2_pool.reset();
                    }
                    std::vector<uint8_t>().swap(b->data);
                    b->compressed = false;
                    used_ -= freed_cap;
                }
            }
            if (async_gpu_pending)
                t.sync();
        } catch (...) {
            if (async_gpu_pending) {
                try {
                    t.sync();
                } catch (...) {
                }
            }
            remove(it);
            throw;
        }

        if (any_from_ram)
            ++ram_hits_;
        else
            ++vram_hits_;
        best->seq = ++sequence;
        entries.splice(entries.begin(), entries, it);
        const auto logits_res = best->logits_in_vram()
                                    ? PayloadResidency::DeviceResident
                                    : (!best->state.logits.empty() ? PayloadResidency::Host
                                                                   : PayloadResidency::None);
        const auto assistant_res =
            best->assistant_in_vram()
                ? PayloadResidency::DeviceResident
                : (!best->state.assistant_kv.empty() ? PayloadResidency::Host
                                                     : PayloadResidency::None);
        State out{best->state.prefix,
                  best->logits_in_vram() ? std::vector<float>{} : best->state.logits,
                  best->state.rng,
                  best->state.seed,
                  best->state.initialized,
                  best->state.assistant_ctx_len,
                  best->state.assistant_revision,
                  best->assistant_in_vram() ? std::vector<uint8_t>{} : best->state.assistant_kv,
                  logits_res,
                  assistant_res};
        return out;
    }

  private:
    void radix_insert(Checkpoint *cp) {
        const auto &rk = cp->workspace;
        auto &root = roots_[rk];
        if (!root)
            root = std::make_unique<RadixNode>();

        RadixNode *cur = root.get();
        size_t off = 0;
        const auto &ids = cp->state.prefix.ids();
        while (off < ids.size()) {
            auto it = cur->children.find(ids[off]);
            if (it == cur->children.end()) {
                auto leaf = std::make_unique<RadixNode>();
                leaf->edge.assign(ids.begin() + static_cast<std::ptrdiff_t>(off), ids.end());
                leaf->checkpoints.push_back(cp);
                cur->children.emplace(leaf->edge.front(), std::move(leaf));
                return;
            }
            RadixNode *child = it->second.get();
            const size_t max_cmp = std::min(child->edge.size(), ids.size() - off);
            size_t lcp = 0;
            while (lcp < max_cmp && child->edge[lcp] == ids[off + lcp])
                ++lcp;

            if (lcp == child->edge.size()) {
                cur = child;
                off += lcp;
                continue;
            }

            auto split = std::make_unique<RadixNode>();
            split->edge.assign(child->edge.begin(),
                               child->edge.begin() + static_cast<std::ptrdiff_t>(lcp));
            child->edge.erase(child->edge.begin(),
                              child->edge.begin() + static_cast<std::ptrdiff_t>(lcp));
            const int child_first = child->edge.front();
            split->children.emplace(child_first, std::move(it->second));

            if (off + lcp == ids.size()) {
                split->checkpoints.push_back(cp);
            } else {
                auto leaf = std::make_unique<RadixNode>();
                leaf->edge.assign(ids.begin() + static_cast<std::ptrdiff_t>(off + lcp), ids.end());
                leaf->checkpoints.push_back(cp);
                split->children.emplace(leaf->edge.front(), std::move(leaf));
            }
            it->second = std::move(split);
            return;
        }
        cur->checkpoints.push_back(cp);
    }

    static void compress_single_child(RadixNode *node) {
        if (node->checkpoints.empty() && node->children.size() == 1) {
            auto sole = std::move(node->children.begin()->second);
            node->edge.insert(node->edge.end(), sole->edge.begin(), sole->edge.end());
            node->checkpoints = std::move(sole->checkpoints);
            node->children = std::move(sole->children);
        }
    }

    void radix_remove(Checkpoint *cp) {
        const auto &rk = cp->workspace;
        auto root_it = roots_.find(rk);
        if (root_it == roots_.end())
            return;

        RadixNode *root = root_it->second.get();
        struct Frame {
            RadixNode *parent;
            int key;
            RadixNode *node;
        };
        std::vector<Frame> path;
        RadixNode *cur = root;
        size_t off = 0;
        const auto &ids = cp->state.prefix.ids();
        while (off < ids.size()) {
            auto it = cur->children.find(ids[off]);
            if (it == cur->children.end())
                return;
            RadixNode *child = it->second.get();
            if (ids.size() - off < child->edge.size() ||
                !std::equal(child->edge.begin(), child->edge.end(),
                            ids.begin() + static_cast<std::ptrdiff_t>(off)))
                return;
            path.push_back(Frame{cur, it->first, child});
            off += child->edge.size();
            cur = child;
        }

        auto &cps = cur->checkpoints;
        auto cp_it = std::find(cps.begin(), cps.end(), cp);
        if (cp_it == cps.end())
            return;
        cps.erase(cp_it);

        while (!path.empty()) {
            Frame frame = path.back();
            path.pop_back();
            if (frame.node->checkpoints.empty() && frame.node->children.empty()) {
                frame.parent->children.erase(frame.key);
                continue;
            }
            compress_single_child(frame.node);
            break;
        }

        if (root->checkpoints.empty() && root->children.empty())
            roots_.erase(root_it);
    }

    Checkpoint *find_longest_prefix(const std::string &workspace, const PrefixKey &key,
                                    std::span<const int> prompt,
                                    const std::string &session = "") const {
        const auto &rk = workspace;
        auto root_it = roots_.find(rk);
        if (root_it == roots_.end())
            return nullptr;

        const RadixNode *cur = root_it->second.get();
        Checkpoint *best = nullptr;
        size_t off = 0;

        for (;;) {
            for (Checkpoint *cp : cur->checkpoints) {
                if (cp->workspace == workspace && cp->key == key &&
                    (cp->state.prefix.has_logits() ||
                     cp->state.prefix.ids().size() < prompt.size()) &&
                    cp->state.prefix.ids().size() <= prompt.size() &&
                    cp->state.prefix.position() == static_cast<int>(cp->state.prefix.ids().size()) &&
                    extends(prompt, cp->state.prefix.ids())) {
                    auto rank = [&](const Checkpoint *c) {
                        return std::tuple(c->state.prefix.position(), c->session == session,
                                          c->seq);
                    };
                    if (!best || rank(cp) > rank(best))
                        best = cp;
                }
            }
            if (off == prompt.size())
                break;
            auto it = cur->children.find(prompt[off]);
            if (it == cur->children.end())
                break;
            const RadixNode *child = it->second.get();
            if (prompt.size() - off < child->edge.size() ||
                !std::equal(child->edge.begin(), child->edge.end(),
                            prompt.begin() + static_cast<std::ptrdiff_t>(off)))
                break;
            off += child->edge.size();
            cur = child;
        }
        return best;
    }
};
} // namespace muse
