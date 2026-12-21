#include "attention.hpp"
#include "engine.hpp"
#include "layouts.hpp"
#include "model.hpp"
#include "quant.hpp"
#include "workspace.hpp"
#include <cassert>
#include <cmath>
#include <random>
#include <vector>
using namespace muse;

template <class F> void reject(F f) {
    try {
        f();
    } catch (const std::invalid_argument &) {
        return;
    }
    assert(false);
}

void check_ranges(int pos, int slots, bool local, int splits, const std::vector<int> &written = {}) {
    int t = local ? std::max(0, pos - window + 1) : 0;
    for (int i = 0; i < splits; ++i) {
        auto ranges = key_ranges(pos, slots, local, i, splits);
        assert(ranges.first.length > 0);
        assert(ranges.second.first == 0);
        for (auto span : {ranges.first, ranges.second}) {
            assert(span.first >= 0 && span.length >= 0 && span.first + span.length <= slots);
            assert(local || span.first == t || span.length == 0);
            if (!written.empty()) {
                for (int j = 0; j < span.length; ++j) {
                    assert(span.first + j == (t + j) % slots);
                    assert(written[span.first + j] == t + j);
                }
            }
            t += span.length;
        }
    }
    assert(t == pos + 1);
}

void check_ring(int c, int u) {
    Plan p(c, u);
    std::vector<int> slots(p.ring, -1);
    for (int start = 0; start < c; start += u) {
        int end = std::min(start + u, c);
        for (int t = start; t < end; ++t)
            slots[t % p.ring] = t;
        for (int t = start; t < end; ++t) {
            check_ranges(t, p.ring, true, 1, slots);
            if (t >= 7 && (t == start || t == end - 1))
                check_ranges(t, p.ring, true, 8, slots);
        }
    }
}

void check_generation() {
    int prompt[] = {200000, eot, 7};
    Plan p(10, 5);
    int appended[] = {200000, eot, 7, 42};
    int different[] = {200000, 1, 7};
    assert(extends(prompt, {}));
    assert(extends(prompt, prompt));
    assert(extends(appended, prompt));
    assert(!extends(prompt, appended));
    assert(!extends(different, prompt));
    for (int stop : {eos, eot, 13}) {
        int calls = 0;
        auto result = generate(p, prompt, 3, [&](std::span<const int> ids) {
            if (calls == 0)
                assert(ids.size() == 3 && ids[1] == eot);
            else
                assert(ids.size() == 1 && ids[0] == 13);
            ++calls;
            return stop;
        });
        assert(calls == (stop == 13 ? 3 : 1) && int(result.size()) == calls);
    }
    reject([&] {
        generate(p, prompt, 8, [](auto) {
            assert(false);
            return 0;
        });
    });
}

template <class Layout, bool Paired = false>
void check_layout(const std::vector<Q4> &source, int blocks, const std::vector<A8> &x) {
    size_t count = source.size();
    std::vector<uint8_t> storage(count * Layout::bytes);
    auto w = Layout::view(storage.data(), count);
    assert(uintptr_t(storage.data()) % 16 == 0);
    for (size_t i = 0; i < count; ++i) {
        size_t idx = Paired ? paired_index(i / blocks, blocks, i % blocks) : i;
        assert(idx < count);
        w.put(idx, source[i]);
    }
    for (size_t i = 0; i < count; ++i) {
        size_t idx = Paired ? (i / (2 * blocks)) * 2 * blocks + 2 * (i % blocks) + (i / blocks) % 2 : i;
        const auto &original = source[i];
        if constexpr (requires { w.unpack(idx); }) {
            auto restored = w.unpack(idx);
            assert(!memcmp(&restored, &original, sizeof(Q4)));
        }
        for (int g = 0; g < 8; ++g) {
            const auto &a = x[8 * (i % blocks) + g];
            auto v = group(w, idx, g);
            auto f = factors(original, g);
            float alpha = float(original.d) * f.scale, beta = float(original.dmin) * f.min;
            if constexpr (Layout::bytes == 160) {
                alpha = float(_Float16(alpha));
                beta = float(_Float16(beta));
            }
            assert(v.alpha == alpha && v.beta == beta);
            int dot = 0, ref = 0;
            for (int j = 0; j < 32; ++j) {
                int offset = (g / 2) * 32 + j;
                int shift = 4 * (g % 2);
                dot += ((v.codes[offset] >> shift) & 15) * a.codes[j];
                ref += ((original.codes[offset] >> shift) & 15) * a.codes[j];
            }
            assert(dot == ref);
            float dx = float(a.dx);
            assert(v.apply(a, dot) == alpha * dx * ref - beta * (dx * a.sum));
        }
    }
}

void layouts(const std::vector<Q4> &source, int blocks) {
    std::mt19937 rng(906);
    std::vector<A8> x(8 * blocks);
    for (auto &a : x) {
        a.dx = _Float16(.125f);
        for (auto &code : a.codes) {
            code = int(rng() % 255) - 127;
            a.sum += code;
        }
    }
    check_layout<Split>(source, blocks, x);
    check_layout<Packed>(source, blocks, x);
    check_layout<Packed, true>(source, blocks, x);
    check_layout<Folded<_Float16>>(source, blocks, x);
    check_layout<Folded<float>>(source, blocks, x);
}

void check_folded() {
    alignas(16) uint8_t buf[160];
    auto layout = Folded<_Float16>::view(buf, 1);
    Q4 w{};
    w.d = _Float16(65504);
    w.meta[0] = 2;
    try {
        layout.put(0, w);
        assert(false);
    } catch (const std::overflow_error &) {
    }
    std::mt19937 rng(906);
    for (int k : {4096, 6656, 19968}) {
        std::vector<Q4> source(4 * k / 256);
        for (auto &block : source) {
            block.d = _Float16(.001f);
            block.dmin = _Float16(.007f);
            for (auto &byte : block.meta)
                byte = rng();
            for (auto &byte : block.codes)
                byte = rng();
        }
        layouts(source, k / 256);
    }
    static_assert(sizeof(size_t) >= 8);
    assert(paired_index(202047, 256, 255) * 128 == size_t(202048) * 256 * 128 - 128);
}

void real_rows(const char *path) {
    FILE *f = fopen(path, "rb");
    assert(f);
    for (int blocks : {26, 78}) {
        std::vector<Q4> source(2 * blocks);
        assert(fread(source.data(), sizeof(Q4), source.size(), f) == source.size());
        layouts(source, blocks);
    }
    assert(fgetc(f) == EOF);
    fclose(f);
}

void check_workspace() {
    for (int c : {1, 13, 2049, 8192, max_context}) {
        for (int m : {1, 5, 64, 511, 512}) {
            if (m > c)
                continue;
            Plan p(c, m, Cache::Q);
            Allocation layout(p);
            assert(layout.scratch_offset % 256 == 0);
            assert(layout.scratch_offset >= weight_bytes + p.kv_bytes());
            assert(layout.scratch_offset < weight_bytes + p.kv_bytes() + 256);
            assert(fit(p, layout.bytes()).chunk == m);
            if (m > 1) {
                auto smaller = fit(p, layout.bytes() - 1);
                assert(smaller.chunk == smaller_chunk(p).chunk);
                assert(smaller.capacity == c && smaller.cache == p.cache);
            }
            auto storage = std::make_unique_for_overwrite<uint8_t[]>(layout.scratch_bytes);
            Workspace w;
            assert(w.layout(p, storage.get()) == layout.scratch_bytes);
            auto addr = [&](auto *ptr) { return reinterpret_cast<uint8_t *>(ptr) - storage.get(); };
            auto after = [&](auto *ptr, size_t count, auto *next) {
                assert(addr(ptr) >= 0 && addr(ptr) % 256 == 0);
                assert(size_t(addr(ptr)) + sizeof(*ptr) * count <= size_t(addr(next)));
            };
            after(w.x, m * hidden, w.u);
            after(w.u, m * hidden, w.a);
            after(w.a, m * ffn / 32, w.rope);
            after(w.rope, m * 64, w.ids);
            after(w.ids, c, w.status);
            after(w.status, 2, w.q);
            assert(w.q == w.gate && w.q == w.logits);
            auto end = storage.get() + layout.scratch_bytes;
            after(w.q, m * 4096, w.k);
            after(w.k, m * 256, w.v);
            after(w.v, m * 256, w.g);
            after(w.g, m * 4096, w.att);
            after(w.att, m * 4096, w.partial);
            after(w.partial, 32 * decode_splits(c - 1), end);
            after(w.gate, m * ffn, w.up);
            after(w.up, m * ffn, end);
            after(w.logits, vocab, w.winners);
            after(w.winners, winner_groups, end);
        }
    }
}
int main(int argc, char **argv) {
    check_workspace();
    if (argc == 2)
        real_rows(argv[1]);
    check_generation();
    check_folded();
    assert(tensors().size() == 731);
    assert(tensor("output_norm.weight").offset + hidden * 4 == file_bytes);
    reject([] { tensor("blk.52.attn_q.weight"); });
    for (int u : {1, 5, 64, 511, 512})
        check_ring(8193, u);
    check_ring(7, 7);
    for (int pos : {0, 1, 2047, 2048, 2049, 4097, 8192, 131071, max_context - 1}) {
        check_ranges(pos, max_context, false, 1);
        check_ranges(pos, max_context, false, decode_splits(pos));
    }
    Plan p(131072, 512);
    assert(p.kv_bytes() == 1847066624);
    assert(Plan(131072, 512, Cache::QG).kv_bytes() == 1029177344);
    assert(Plan(131072, 512, Cache::Q).kv_bytes() == 981254144);
    assert(Plan(max_context, 512).kv_bytes() == 14060879872ULL);
    reject([] { Plan bad(max_context + 1, 1); });
    reject([] { Plan bad(100, 101); });
    int ids[] = {200008, 0, vocab - 1};
    p.validate(p.capacity - 4, ids, 1);
    reject([&] { p.validate(p.capacity - 3, ids, 1); });
    reject([&] { p.validate(0, {}); });
    ids[0] = vocab;
    reject([&] { p.validate(0, ids); });
    ids[0] = -1;
    reject([&] { p.validate(0, ids); });

    alignas(16) uint8_t data[128 * 4];
    alignas(16) Factors meta[8 * 4];
    alignas(16) Scales scales[4];
    Packed pack{data, meta, scales};
    std::mt19937 rng(906);
    for (int trial = 0; trial < 1024; ++trial) {
        Q4 w{};
        w.d = _Float16(0.125f);
        w.dmin = _Float16(0.25f);
        for (auto &b : w.meta)
            b = trial < 2 ? trial * 255 : rng();
        for (auto &b : w.codes)
            b = rng();
        pack.put(trial % 4, w);
        auto back = pack.unpack(trial % 4);
        assert(!memcmp(&back, &w, sizeof(w)));
        for (int g = 0; g < 8; ++g) {
            A8 x{};
            x.dx = _Float16(0.5f);
            int dot = 0;
            float ref = 0;
            for (int j = 0; j < 32; ++j) {
                int a = int(rng() % 255) - 127;
                x.sum += a;
                dot += a * ((w.codes[32 * (g / 2) + j] >> (4 * (g % 2))) & 15);
                ref += decode(w, g * 32 + j) * a * float(x.dx);
            }
            assert(group(&w, 0, g).apply(x, dot) == ref);
        }
    }
}
