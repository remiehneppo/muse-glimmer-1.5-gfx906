#pragma once
#include "engine.hpp"

namespace muse {
// Exercise the real cache with a destructive intervening forward. Keep an
// independent copy for byte comparisons, including positions across ring wrap.
inline void verify_cache(MuseEngine &engine, const std::vector<int> &ids, bool lz4, bool synthetic) {
    auto transfer = engine.transfer();
    int n = int(ids.size());
    int local = std::min(n, window);
    SamplerConfig cfg{0.8f, 32, 0.95f, 1234};
    engine.reset();
    if (synthetic) {
        // Seed valid artificial KV for the long prefix and compute a real final chunk.
        // This exercises the same physical strides, attention and absolute positions.
        auto &ws = engine.workspace();
        Plan plan(ws.capacity, ws.chunk);
        SessionCache::State seed{PrefixState(plan), {}, 0, 0, false, 0, {}, {}};
        seed.prefix.prepare(engine.prefix_key(), ids);
        int start = std::max(0, n - ws.chunk);
        for (int pos = 0; pos < start; pos += ws.chunk) {
            auto span = std::span(ids).subspan(pos, std::min(start - pos, ws.chunk));
            seed.prefix.forward(span, [](int, auto) { return false; });
            for (bool swa : {false, true}) {
                if (swa && pos + ws.chunk <= start - window)
                    continue;
                std::vector<uint8_t> data(transfer.bytes(swa, int(span.size())));
                for (size_t i = 0; i < data.size(); ++i)
                    data[i] = uint8_t((i * 13 + pos / 7 + i / 256) % 32);
                transfer.copy(swa, pos, int(span.size()), data.data(), true);
            }
        }
        engine.restore_snapshot(seed);
    }
    engine.generate_tokens(ids, 1, cfg);
    auto before = engine.snapshot();
    SessionCache cache(4ULL << 30, 2, 512, 1, lz4);
    auto key = engine.prefix_key();
    cache.save("test", "a", key, before, transfer);
    auto read = [&](bool swa) {
        int count = swa ? local : n;
        std::vector<unsigned char> data(transfer.bytes(swa, count));
        for (int off = 0; off < count; off += 512)
            transfer.copy(swa, n - count + off, std::min(count - off, 512),
                          data.data() + size_t(off) * transfer.bytes(swa, 1), false);
        return data;
    };
    auto global_bytes = read(false);
    auto local_bytes = read(true);
    auto suffix = ids;
    suffix.push_back(17);
    auto reference = engine.generate_tokens(suffix, 8, cfg);
    auto expected = engine.snapshot();
    engine.reset();
    engine.generate_tokens(std::vector<int>(std::min(n, 512), 83), 3, cfg);
    engine.reset();
    auto hit = cache.restore("test", key, ids, transfer);
    if (!hit)
        throw std::runtime_error("missing checkpoint");
    engine.restore_snapshot(*hit);
    auto same = [](const auto &a, const auto &b) {
        return a.prefix.ids() == b.prefix.ids() && a.prefix.schedule() == b.prefix.schedule() &&
               a.initialized == b.initialized && a.rng == b.rng && a.seed == b.seed &&
               a.logits.size() == b.logits.size() && !a.logits.empty() &&
               !std::memcmp(a.logits.data(), b.logits.data(), a.logits.size() * sizeof(float));
    };
    if (!same(before, engine.snapshot()) || read(false) != global_bytes || read(true) != local_bytes)
        throw std::runtime_error("KV, logits or sampler state changed on restore");
    if (reference != engine.generate_tokens(suffix, 8, cfg) || !same(expected, engine.snapshot()))
        throw std::runtime_error("continuation differs after restore");
}
} // namespace muse
