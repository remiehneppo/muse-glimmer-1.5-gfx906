#pragma once
#include "prefix.hpp"
#include "vram_pool.hpp"
#include <atomic>
#include <list>
#include <memory>
#include <span>
#include <tuple>
#include <unordered_map>

#ifdef MUSE_LZ4
// Stable C ABI, also usable on ROCm hosts with only the runtime package.
extern "C" int LZ4_compress_default(const char *, char *, int, int);
extern "C" int LZ4_decompress_safe(const char *, char *, int, int);
#endif
namespace muse {
// Single GPU worker. A checkpoint owns references to immutable native blocks stored in
// either L1 HBM2 VramSlab pool or L2 Host DDR4 RAM (preferring bounded pinned L2 slabs for
// zero-memcpy PCIe DMA, with automatic fallback to pageable std::vector and LRU demotion
// L1 -> L2 / promotion L2 -> L1 on restore).
class SessionCache {
  public:
    struct State {
        PrefixState prefix;
        std::vector<float> logits;
        uint64_t rng, seed;
        bool initialized;
        int assistant_ctx_len = 0;
        std::string assistant_revision;
        std::vector<uint8_t> assistant_kv;
    };

  private:
    struct Block {
        bool local = false;
        int start = 0, count = 0;
        std::vector<uint8_t> data;
        size_t raw_bytes = 0;
        VramSlab vram{};
        std::shared_ptr<VramAllocator> vram_alloc;
        VramSlab pinned_l2{};
        std::shared_ptr<VramAllocator> pinned_l2_alloc;
        uint8_t *pinned_l2_ptr = nullptr;
        bool published = false, compressed = false;

        Block() = default;
        Block(const Block &) = delete;
        Block &operator=(const Block &) = delete;
        ~Block() {
            if (vram.valid() && vram_alloc)
                vram_alloc->free(vram);
            if (pinned_l2.valid() && pinned_l2_alloc)
                pinned_l2_alloc->free(pinned_l2);
        }

        bool in_vram() const { return vram.valid() && vram_alloc != nullptr; }
        bool in_pinned_l2() const { return pinned_l2.valid() && pinned_l2_alloc != nullptr; }
        uint8_t *host_ptr() { return pinned_l2_ptr ? pinned_l2_ptr : data.data(); }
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
        VramSlab assistant_vram{};
        std::shared_ptr<VramAllocator> assistant_vram_alloc;
        size_t assistant_raw_bytes = 0;
        VramSlab logits_vram{};
        std::shared_ptr<VramAllocator> logits_vram_alloc;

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
    size_t vram_budget = 0, vram_hits_ = 0, ram_hits_ = 0, demotions_ = 0;
    std::shared_ptr<VramAllocator> last_vram_alloc_;
    int max_sessions, block_tokens, min_tokens;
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
                !std::equal(a.ids().begin() + n, a.ids().begin() + n + count, b.ids().begin() + n))
                break;
            n += count;
        }
        return n;
    }

    template <class T>
    static constexpr bool has_copy_blocks = requires(T &t, std::span<const BlockTransferOp> ops) {
        t.copy_blocks(ops, false);
    };
    template <class T>
    static constexpr bool has_pinned_l2 = requires(T &t, VramSlab slab) {
        { t.pinned_l2_allocator() } -> std::convertible_to<std::shared_ptr<VramAllocator>>;
        { t.pinned_l2_ptr(slab) } -> std::convertible_to<uint8_t *>;
    };
    template <class T>
    static constexpr bool has_vram_pool =
        requires(T &t, std::span<const DeviceBlockOp> dops, VramSlab slab, void *host, size_t n) {
            { t.vram_capacity() } -> std::convertible_to<size_t>;
            { t.vram_allocator() } -> std::convertible_to<std::shared_ptr<VramAllocator>>;
            t.copy_device_blocks(dops, false);
            t.demote_vram_to_host(slab, host, n);
        };
    template <class T>
    static constexpr bool has_logits_vram = requires(T &t, VramSlab slab, void *host) {
        { t.logits_bytes() } -> std::convertible_to<size_t>;
        t.copy_logits_device(slab, false);
        t.demote_logits_to_host(slab, host);
    };
    template <class T>
    static constexpr bool has_assistant_vram = requires(T &t, int ctx, VramSlab slab) {
        { t.has_assistant() } -> std::convertible_to<bool>;
        { t.assistant_bytes(ctx) } -> std::convertible_to<size_t>;
        t.copy_assistant_device(ctx, slab, false);
    };
    template <class T>
    static constexpr bool has_sync = requires(T &t) { t.sync(); };

    void maybe_compress_block(Block &b) {
#ifdef MUSE_LZ4
        if (compress && !b.compressed && !b.in_pinned_l2() && b.data.size() > 128) {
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

    template <class Transfer>
    size_t alloc_host_storage(Block &b, Transfer &t) {
        if constexpr (has_pinned_l2<Transfer>) {
            if (!compress) {
                auto palloc = t.pinned_l2_allocator();
                VramSlab pslab{};
                if (palloc && palloc->alloc(b.raw_bytes, pslab)) {
                    b.pinned_l2 = pslab;
                    b.pinned_l2_alloc = palloc;
                    b.pinned_l2_ptr = t.pinned_l2_ptr(pslab);
                    return pslab.bytes;
                }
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

    // Ensure a VramSlab of `need_bytes` can be allocated from `alloc`, demoting oldest L1
    // blocks/logits/assistant rings to L2 Host RAM (or evicting LRU entries if L2 cannot fit them).
    template <class Transfer>
    bool alloc_vram_with_demote(size_t need_bytes, VramSlab &out, Transfer &t,
                                const std::vector<std::shared_ptr<Block>> &pinned_blocks,
                                const Checkpoint *pinned_cp, size_t extra_ram_reserved) {
        if constexpr (!has_vram_pool<Transfer>) {
            (void)need_bytes;
            (void)out;
            (void)t;
            (void)pinned_blocks;
            (void)pinned_cp;
            (void)extra_ram_reserved;
            return false;
        } else {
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
                    if constexpr (has_logits_vram<Transfer>) {
                        if (it->logits_in_vram()) {
                            const size_t raw = t.logits_bytes();
                            if (used_ + extra_ram_reserved + raw <= budget) {
                                std::vector<float> tmp(raw / sizeof(float));
                                t.demote_logits_to_host(it->logits_vram, tmp.data());
                                const size_t old_meta = it->metadata;
                                it->state.logits = std::move(tmp);
                                it->metadata += it->state.logits.capacity() * sizeof(float);
                                used_ += (it->metadata - old_meta);
                                it->logits_vram_alloc->free(it->logits_vram);
                                it->logits_vram = {};
                                it->logits_vram_alloc.reset();
                                ++demotions_;
                                progressed = true;
                                if (alloc->alloc(need_bytes, out))
                                    return true;
                                continue;
                            }
                        }
                    }
                    if (it->assistant_in_vram()) {
                        const size_t raw = it->assistant_raw_bytes;
                        if (used_ + extra_ram_reserved + raw <= budget) {
                            std::vector<uint8_t> tmp(raw);
                            t.demote_vram_to_host(it->assistant_vram, tmp.data(), raw);
                            const size_t old_meta = it->metadata;
                            it->state.assistant_kv = std::move(tmp);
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
                            continue;
                        }
                    }
                    for (auto &b : it->blocks) {
                        if (!b || !b->in_vram() || ptr_in_list(pinned_blocks, b.get()))
                            continue;
                        const size_t raw = b->raw_bytes;
                        const size_t old_cap = b->host_payload_cap();
                        while (used_ + extra_ram_reserved + raw > budget && !entries.empty()) {
                            auto victim = std::prev(entries.end());
                            if (&*victim == pinned_cp || &*victim == &*it)
                                break;
                            remove(victim, true);
                        }
                        if (used_ + extra_ram_reserved + raw > budget) {
                            remove(it, true);
                            progressed = true;
                            break;
                        }
                        (void)alloc_host_storage(*b, t);
                        t.demote_vram_to_host(b->vram, b->host_ptr(), raw);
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
                    if (progressed)
                        break;
                }
                if (alloc->alloc(need_bytes, out))
                    return true;
                if (!progressed)
                    break;
            }
            return false;
        }
    }

  public:
    SessionCache(size_t bytes, int sessions, int block, int minimum, bool lz4 = false,
                 size_t vram_bytes = 0)
        : budget(bytes), vram_budget(vram_bytes), max_sessions(sessions), block_tokens(block),
          min_tokens(minimum), compress(lz4) {
#ifndef MUSE_LZ4
        if (compress)
            throw std::invalid_argument("LZ4 unavailable in this build");
#endif
        if (sessions < 1 || block < 1 || minimum < 0)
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

    template <class Transfer>
    void save(std::string ws, std::string session, PrefixKey key, State state, Transfer &t) {
        key.validate();
        int n = state.prefix.position();
        size_t eff_vram_cap = vram_budget;
        if constexpr (has_vram_pool<Transfer>) {
            eff_vram_cap = t.vram_capacity();
            if (eff_vram_cap > 0)
                last_vram_alloc_ = t.vram_allocator();
        }
        if ((!budget && !eff_vram_cap) || !n || n < min_tokens)
            return;

        Checkpoint cp(ws, session, key, std::move(state), {}, ++sequence, 0);
        const auto &prefix = cp.state.prefix;
        size_t strings = key.model_revision.size() + key.tokenizer_hash.size() + key.kv_layout.size() +
                         key.arithmetic.size();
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
        if constexpr (has_assistant_vram<Transfer>) {
            if (eff_vram_cap > 0 && t.has_assistant() && cp.state.assistant_ctx_len > 0 &&
                cp.state.assistant_kv.empty()) {
                assistant_need = t.assistant_bytes(cp.state.assistant_ctx_len);
                want_assistant_vram = assistant_need > 0;
            }
        }
        size_t logits_need = 0;
        bool want_logits_vram = false;
        if constexpr (has_logits_vram<Transfer>) {
            if (eff_vram_cap > 0 && prefix.has_logits() && cp.state.logits.empty()) {
                logits_need = t.logits_bytes();
                want_logits_vram = logits_need > 0;
            }
        }

        const size_t total_kv_need =
            t.bytes(false, n) + t.bytes(true, n - local_start) + assistant_need + logits_need;
        const size_t meta_overhead = cp.metadata + slots * (sizeof(Block) + 96);
        if (eff_vram_cap == 0) {
            if (meta_overhead > budget || meta_overhead + total_kv_need > budget)
                return;
        } else {
            if (budget > 0 && meta_overhead > budget)
                return;
            if (total_kv_need > budget + eff_vram_cap)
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
                cp.blocks[b->local ? globals + index - local_start / block_tokens : index] = b;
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
                new_payload += b->raw_bytes;
            if (added_ram + new_payload > budget)
                return;
            while (used_ + added_ram + new_payload > budget)
                remove(std::prev(entries.end()), true);
        } else if (budget > 0) {
            while (used_ + added_ram > budget && !entries.empty())
                remove(std::prev(entries.end()), true);
        }

        std::vector<BlockTransferOp> ram_ops;
        std::vector<std::shared_ptr<Block>> ram_blocks;
        std::vector<DeviceBlockOp> vram_ops;
        std::vector<std::shared_ptr<Block>> vram_blocks;

        try {
            if constexpr (has_vram_pool<Transfer>) {
                if (eff_vram_cap > 0) {
                    auto alloc = t.vram_allocator();
                    size_t pending_ram_bytes = 0;
                    for (auto &b : new_blocks) {
                        VramSlab slab{};
                        if (alloc_vram_with_demote(b->raw_bytes, slab, t, cp.blocks, &cp,
                                                   added_ram + pending_ram_bytes)) {
                            b->vram = slab;
                            b->vram_alloc = alloc;
                            vram_ops.push_back(DeviceBlockOp{b->local, b->start, b->count, slab});
                            vram_blocks.push_back(b);
                        } else {
                            if (budget == 0 ||
                                used_ + added_ram + pending_ram_bytes + b->raw_bytes > budget) {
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
                        t.copy_device_blocks(vram_ops, false);
                    if (!ram_ops.empty()) {
                        t.copy_blocks(ram_ops, false);
                        for (auto &b : ram_blocks) {
                            size_t before_cap = b->host_payload_cap();
                            maybe_compress_block(*b);
                            pending_ram_bytes -= (before_cap - b->host_payload_cap());
                        }
                    }
                    added_ram += pending_ram_bytes;
                }
            }

            if (eff_vram_cap == 0) {
                for (auto &b : new_blocks) {
                    (void)alloc_host_storage(*b, t);
                    ram_ops.push_back(BlockTransferOp{b->local, b->start, b->count, b->host_ptr()});
                    ram_blocks.push_back(b);
                }
                if constexpr (has_copy_blocks<Transfer>) {
                    if (!ram_ops.empty())
                        t.copy_blocks(ram_ops, false);
                } else {
                    for (auto &op : ram_ops)
                        t.copy(op.local, op.start, op.count, op.host, false);
                }
                for (auto &b : ram_blocks) {
                    maybe_compress_block(*b);
                    added_ram += b->host_payload_cap();
                }
            }

            if constexpr (has_logits_vram<Transfer> && has_vram_pool<Transfer>) {
                if (want_logits_vram) {
                    VramSlab lslab{};
                    if (alloc_vram_with_demote(logits_need, lslab, t, cp.blocks, &cp, added_ram)) {
                        t.copy_logits_device(lslab, false);
                        cp.logits_vram = lslab;
                        cp.logits_vram_alloc = t.vram_allocator();
                    } else if (budget > 0 && used_ + added_ram + logits_need <= budget) {
                        cp.state.logits.resize(logits_need / sizeof(float));
                        VramSlab tmp{};
                        if (t.vram_allocator() && t.vram_allocator()->alloc(logits_need, tmp)) {
                            t.copy_logits_device(tmp, false);
                            t.demote_logits_to_host(tmp, cp.state.logits.data());
                            t.vram_allocator()->free(tmp);
                            cp.metadata += cp.state.logits.capacity() * sizeof(float);
                            added_ram += cp.state.logits.capacity() * sizeof(float);
                        } else {
                            cp.state.prefix.discard_logits();
                            cp.state.logits.clear();
                        }
                    } else {
                        cp.state.prefix.discard_logits();
                    }
                }
            }

            if constexpr (has_assistant_vram<Transfer> && has_vram_pool<Transfer>) {
                if (want_assistant_vram) {
                    VramSlab aslab{};
                    if (alloc_vram_with_demote(assistant_need, aslab, t, cp.blocks, &cp,
                                               added_ram)) {
                        t.copy_assistant_device(cp.state.assistant_ctx_len, aslab, false);
                        cp.assistant_vram = aslab;
                        cp.assistant_vram_alloc = t.vram_allocator();
                        cp.assistant_raw_bytes = assistant_need;
                    } else if (budget > 0 && used_ + added_ram + assistant_need <= budget) {
                        cp.state.assistant_kv.resize(assistant_need);
                        t.copy_assistant(cp.state.assistant_ctx_len, cp.state.assistant_kv.data(),
                                         false);
                        cp.metadata += cp.state.assistant_kv.capacity();
                        added_ram += cp.state.assistant_kv.capacity();
                    } else {
                        cp.state.assistant_ctx_len = 0;
                        cp.state.assistant_revision.clear();
                    }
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

    template <class Transfer>
    std::optional<State> restore(std::string ws, PrefixKey key, std::span<const int> prompt,
                                 Transfer &t, const std::string &session = "") {
        key.validate();
        auto best = find_longest_prefix(ws, key, prompt, session);
        if (!best)
            return {};
        auto it = std::find_if(entries.begin(), entries.end(), [&](auto &cp) { return &cp == best; });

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

            if constexpr (has_logits_vram<Transfer>) {
                if (best->logits_in_vram()) {
                    t.copy_logits_device(best->logits_vram, true);
                    async_gpu_pending = true;
                }
            }
            if constexpr (has_assistant_vram<Transfer>) {
                if (best->assistant_in_vram() && t.has_assistant()) {
                    t.copy_assistant_device(best->state.assistant_ctx_len, best->assistant_vram,
                                            true, false);
                    async_gpu_pending = true;
                }
            }
            if constexpr (has_vram_pool<Transfer>) {
                if (!vram_ops.empty()) {
                    t.copy_device_blocks(vram_ops, true, false);
                    async_gpu_pending = true;
                }
            }
            if (!ram_ops.empty()) {
                if constexpr (has_copy_blocks<Transfer>) {
                    t.copy_blocks(ram_ops, true);
                    async_gpu_pending = false;
                } else {
                    for (auto &op : ram_ops)
                        t.copy(op.local, op.start, op.count, op.host, true);
                }
            }

            if constexpr (has_vram_pool<Transfer>) {
                if (!ram_blocks.empty() && t.vram_capacity() > 0) {
                    auto alloc = t.vram_allocator();
                    std::vector<DeviceBlockOp> promo_ops;
                    std::vector<std::shared_ptr<Block>> promo_blocks;
                    promo_ops.reserve(ram_blocks.size());
                    promo_blocks.reserve(ram_blocks.size());
                    for (auto &b : ram_blocks) {
                        VramSlab slab{};
                        if (!alloc_vram_with_demote(b->raw_bytes, slab, t, best->blocks, best, 0))
                            break;
                        b->vram = slab;
                        b->vram_alloc = alloc;
                        promo_ops.push_back(DeviceBlockOp{b->local, b->start, b->count, slab});
                        promo_blocks.push_back(b);
                    }
                    if (!promo_ops.empty()) {
                        t.copy_device_blocks(promo_ops, false, false);
                        async_gpu_pending = true;
                        for (auto &b : promo_blocks) {
                            size_t freed_cap = b->host_payload_cap();
                            if (b->in_pinned_l2()) {
                                b->pinned_l2_alloc->free(b->pinned_l2);
                                b->pinned_l2 = {};
                                b->pinned_l2_alloc.reset();
                                b->pinned_l2_ptr = nullptr;
                            }
                            std::vector<uint8_t>().swap(b->data);
                            b->compressed = false;
                            used_ -= freed_cap;
                        }
                    }
                }
            }
            if constexpr (has_sync<Transfer>) {
                if (async_gpu_pending)
                    t.sync();
            }
        } catch (...) {
            remove(it);
            throw;
        }

        if (any_from_ram)
            ++ram_hits_;
        else
            ++vram_hits_;
        best->seq = ++sequence;
        entries.splice(entries.begin(), entries, it);
        State out{best->state.prefix,
                  best->logits_in_vram() ? std::vector<float>{} : best->state.logits,
                  best->state.rng,
                  best->state.seed,
                  best->state.initialized,
                  best->state.assistant_ctx_len,
                  best->state.assistant_revision,
                  best->assistant_in_vram() ? std::vector<uint8_t>{} : best->state.assistant_kv};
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
                    (cp->state.prefix.has_logits() || cp->state.prefix.ids().size() < prompt.size()) &&
                    cp->state.prefix.ids().size() <= prompt.size() &&
                    cp->state.prefix.position() == static_cast<int>(cp->state.prefix.ids().size()) &&
                    extends(prompt, cp->state.prefix.ids())) {
                    auto rank = [&](const Checkpoint *c) {
                        return std::tuple(c->state.prefix.position(), c->session == session, c->seq);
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
