#pragma once
#include "prefix.hpp"
#include <list>
#include <memory>
#include <tuple>
#include <unordered_map>

#ifdef MUSE_LZ4
// Stable C ABI, also usable on ROCm hosts with only the runtime package.
extern "C" int LZ4_compress_default(const char *, char *, int, int);
extern "C" int LZ4_decompress_safe(const char *, char *, int, int);
#endif
namespace muse {
// Single GPU worker. A checkpoint owns references to immutable native blocks.
// The compressed radix index only points into the stable LRU list.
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
        bool local;
        int start, count;
        std::vector<uint8_t> data;
        bool published = false, compressed = false;
        size_t charge() const { return data.capacity() + sizeof(Block) + 96; }
    };
    struct Checkpoint {
        std::string workspace, session;
        PrefixKey key;
        State state;
        std::vector<std::shared_ptr<Block>> blocks;
        uint64_t seq;
        size_t metadata;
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
    int max_sessions, block_tokens, min_tokens;
    bool compress;
    uint64_t sequence = 0;

    using Iter = std::list<Checkpoint>::iterator;
    Iter remove(Iter it, bool eviction = false) {
        radix_remove(&*it);
        used_ -= it->metadata;
        for (auto &b : it->blocks)
            if (b.unique())
                used_ -= b->charge();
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

  public:
    SessionCache(size_t bytes, int sessions, int block, int minimum, bool lz4 = false)
        : budget(bytes), max_sessions(sessions), block_tokens(block), min_tokens(minimum),
          compress(lz4) {
#ifndef MUSE_LZ4
        if (compress)
            throw std::invalid_argument("LZ4 unavailable in this build");
#endif
        if (sessions < 1 || block < 1 || minimum < 0)
            throw std::invalid_argument("invalid cache parameters");
    }
    size_t used() const { return used_; }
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
        if (!budget || !n || n < min_tokens)
            return;
        Checkpoint cp{ws, session, key, std::move(state), {}, ++sequence, 0};
        const auto &prefix = cp.state.prefix;
        // Charge conservative allocator and radix node overhead as well as payloads.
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
        if (cp.metadata + slots * (sizeof(Block) + 96) + t.bytes(false, n) +
                t.bytes(true, n - local_start) >
            budget)
            return;
        cp.blocks.resize(slots);
        // Match each existing history once, avoiding quadratic copies of ID prefixes.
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
        size_t added = cp.metadata;
        for (size_t i = 0; i < slots; ++i) {
            if (cp.blocks[i])
                continue;
            bool local = i >= globals;
            int base = int(local ? i - globals + local_start / block_tokens : i) * block_tokens;
            int pos = std::max(base, local ? local_start : 0);
            int count = std::min(n, base + block_tokens) - pos;
            cp.blocks[i] = std::make_shared<Block>(Block{local, pos, count, {}});
            added += cp.blocks[i]->charge() + t.bytes(local, count);
        }
        // Pin matched blocks across eviction. Reserve for uncompressed data first.
        while (used_ + added > budget)
            remove(std::prev(entries.end()), true);
        try {
            for (auto &b : cp.blocks) {
                if (b->published)
                    continue;
                b->data.resize(t.bytes(b->local, b->count));
                t.copy(b->local, b->start, b->count, b->data.data(), false);
#ifdef MUSE_LZ4
                if (compress && b->data.size() > 128) {
                    int bytes = int(b->data.size());
                    // Require at least 5% savings to justify the extra restore work.
                    std::vector<uint8_t> tmp(bytes - bytes / 20);
                    int packed = LZ4_compress_default(reinterpret_cast<const char *>(b->data.data()),
                                                      reinterpret_cast<char *>(tmp.data()), bytes,
                                                      int(tmp.size()));
                    if (packed > 0) {
                        std::vector<uint8_t>(tmp.begin(), tmp.begin() + packed).swap(b->data);
                        b->compressed = true;
                        added -= bytes - packed;
                    }
                }
#endif
            }
        } catch (...) {
            // Remove charges for formerly shared blocks whose owners were evicted.
            // Newly allocated blocks have not yet been charged.
            for (auto &b : cp.blocks)
                if (b && b.unique() && b->published)
                    used_ -= b->charge();
            throw;
        }
        for (auto &b : cp.blocks)
            b->published = true;
        used_ += added;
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
        try {
            std::vector<uint8_t> scratch;
            for (auto &b : best->blocks) {
                auto data = b->data.data();
#ifdef MUSE_LZ4
                if (b->compressed) {
                    scratch.resize(t.bytes(b->local, b->count));
                    int bytes = LZ4_decompress_safe(reinterpret_cast<const char *>(data),
                                                    reinterpret_cast<char *>(scratch.data()),
                                                    int(b->data.size()), int(scratch.size()));
                    if (bytes != int(scratch.size()))
                        throw std::runtime_error("invalid LZ4 block");
                    data = scratch.data();
                }
#endif
                t.copy(b->local, b->start, b->count, data, true);
            }
        } catch (...) {
            remove(it);
            throw;
        }
        best->seq = ++sequence;
        entries.splice(entries.begin(), entries, it);
        return best->state;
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

            // Split the existing edge at `lcp`.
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
                    // Among identical token paths prefer the requested session's RNG
                    // and exact computation history, then the most recently used snapshot.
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
