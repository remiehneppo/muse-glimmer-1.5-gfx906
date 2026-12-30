#include "prefix.hpp"
#include <cassert>
#include <limits>
#include <numeric>

using namespace muse;

int main() {
    const PrefixKey base{"model", "tokenizer", "fp16", "grouped", std::nullopt};
    PrefixKey enabled = base;
    enabled.adapter = AdapterKey{"revision", "hash", "fp32-v1", 0.75f};
    PrefixState session(Plan(8192, 128));
    const std::vector<int> ids{1, 2, 3}, longer{1, 2, 3, 7}, branch{1, 2, 4};
    auto write = [](int, std::span<const int>) { return true; };
    auto cold = [&](const PrefixKey &key) {
        assert(session.prepare(key, ids) == 0);
        assert(!session.has_logits());
        session.forward(ids, write);
        assert(session.position() == 3 && session.has_logits());
        assert(session.prepare(key, ids) == 3);
    };
    cold(base);
    // Last sampled token is absent from KV.
    auto pos = session.prepare(base, longer);
    assert(pos == 3);
    session.forward(std::span(longer).subspan(pos), [](int p, auto suffix) {
        assert(p == 3 && suffix.size() == 1 && suffix.front() == 7);
        return true;
    });
    cold(base); // shorter
    assert(session.prepare(base, branch) == 0);
    session.forward(branch, write);
    cold(base);
    session.discard_logits();
    cold(base);
    session.discard_logits();
    assert(session.prepare(base, longer) == 3);
    cold(enabled);
    for (int field = 0; field < 8; ++field) {
        auto other = enabled;
        switch (field) {
        case 0: other.adapter->effective_scale = -0.75f; break;
        case 1: other.adapter->revision = "other"; break;
        case 2: other.adapter->sha256 = "other"; break;
        case 3: other.adapter->implementation = "fp16"; break;
        case 4: other.model_revision = "other"; break;
        case 5: other.tokenizer_hash = "other"; break;
        case 6: other.kv_layout = "q4"; break;
        case 7: other.arithmetic = "other"; break;
        }
        cold(other);
        cold(enabled);
    }
    for (float scale : {0.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        auto bad = enabled;
        bad.adapter->effective_scale = scale;
        try {
            session.prepare(bad, ids);
            assert(false);
        } catch (const std::invalid_argument &) {}
        assert(session.prepare(enabled, ids) == 3);
    }
    cold(base);
    try {
        session.prepare(base, ids, 8190);
        assert(false);
    } catch (const std::invalid_argument &) {}
    try {
        session.forward(std::vector<int>(129, 5), write);
        assert(false);
    } catch (const std::invalid_argument &) {}
    assert(session.position() == 3 && session.has_logits());
    session.reset();
    try {
        session.forward(ids, write);
        assert(false);
    } catch (const std::logic_error &) {}
    cold(base);
    session.forward(ids, [](int, auto) { return false; });
    assert(session.position() == 6 && !session.has_logits());
    assert(session.prepare(base, std::vector<int>{1,2,3,1,2,3}) == 0);
    session.reset();
    cold(base);
    try {
        session.forward(ids, [](int, auto) -> bool { throw std::runtime_error("partial KV"); });
        assert(false);
    } catch (const std::runtime_error &) {}
    assert(session.position() == 0 && !session.has_logits());
    std::vector<int> history(5000);
    std::iota(history.begin(), history.end(), 0);
    assert(session.prepare(base, history) == 0);
    for (size_t start = 0; start < history.size(); start += 100)
        session.forward(std::span(history).subspan(start, 100), write);
    assert(session.prepare(base, history) == 5000);
    history.back() = 0;
    assert(session.prepare(base, history) == 0);

    // Full chunks before the edited tail must match a cold prefill schedule.
    PrefixState ring(Plan(8192, 128));
    auto seed_ring = [&](int n) {
        ring.reset();
        ring.prepare(base, history);
        for (int i = 0; i < n; i += 128)
            ring.forward(std::span(history).subspan(i, std::min(128, n - i)), write);
    };
    seed_ring(4224);
    auto edit = history;
    edit[4096] = 17;
    assert(!ring.rewind_last_chunk(enabled, edit));
    assert(!ring.rewind_last_chunk(base, std::span(edit).first(4096)));
    edit[4095] = 17;
    assert(!ring.rewind_last_chunk(base, edit));
    assert(ring.position() == 4224 && ring.has_logits());
    edit[4095] = history[4095];
    assert(ring.rewind_last_chunk(base, edit));
    assert(ring.position() == 4096 && !ring.has_logits());
    assert(ring.prepare(base, edit) == 4096);
    ring.forward(std::span(edit).subspan(4096, 1), write);
    assert(ring.rewind_last_chunk(base, history));
    assert(ring.position() == 4096);
    seed_ring(4225);
    assert(!ring.rewind_last_chunk(base, edit));
    seed_ring(4095);
    ring.forward(std::span(history).subspan(4095, 2), write);
    assert(!ring.rewind_last_chunk(base, edit));

    // SWA ring_watermark_ rejects over-deep rollback and chained rewind, while restored ring allows it.
    Plan capped(8192, 128);
    assert(capped.capacity > capped.ring);
    PrefixState wm(capped);
    std::vector<int> long_ids(2500);
    std::iota(long_ids.begin(), long_ids.end(), 1);
    wm.prepare(base, long_ids);
    for (int i = 0; i < 2500; i += 128)
        wm.forward(std::span(long_ids).subspan(i, std::min(128, 2500 - i)), write);
    bool threw = false;
    try {
        wm.rollback(2500 - (capped.ring - window) - 1);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    assert(threw);
    wm.rollback_restored_ring(2000);
    assert(wm.position() == 2000);

    // Regression: rollback_restored_ring must not drop ring_watermark_ below
    // prev_ring_watermark_, so a later over-deep rollback is still rejected.
    {
        PrefixState wm2(capped);
        wm2.prepare(base, long_ids);
        for (int i = 0; i < 2500; i += 128)
            wm2.forward(std::span(long_ids).subspan(i, std::min(128, 2500 - i)), write);
        wm2.rollback_restored_ring(2000);
        assert(wm2.position() == 2000);
        // Forward a short speculative block; prev_ring_watermark_ is 2432 (the
        // watermark before the final forward to 2500) and ring_watermark_ is 2432
        // after the first rollback_restored_ring(2000).
        wm2.forward(std::span(long_ids).subspan(2000, 10), write);
        assert(wm2.position() == 2010);
        wm2.rollback_restored_ring(2000);
        assert(wm2.position() == 2000);
        bool overdeep_threw = false;
        try {
            wm2.rollback(2000 - (capped.ring - window) - 1);
        } catch (const std::invalid_argument &) {
            overdeep_threw = true;
        }
        assert(overdeep_threw);
    }
}
