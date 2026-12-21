#include "engine.hpp"
#include "model.hpp"
#include "quant.hpp"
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

void check_ring(int c, int u) {
    Plan p(c, u);
    std::vector<int> slots(p.ring, -1);
    for (int start = 0; start < c; start += u) {
        int end = std::min(start + u, c);
        for (int t = start; t < end; ++t)
            slots[t % p.ring] = t;
        for (int t = std::max(0, start - window + 1); t < end; ++t)
            assert(slots[t % p.ring] == t);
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

void real_rows(const char *path) {
    FILE *f = fopen(path, "rb");
    assert(f);
    for (int blocks : {26, 78}) {
        std::vector<Q4> source(2 * blocks);
        assert(fread(source.data(), sizeof(Q4), source.size(), f) == source.size());
        std::vector<uint8_t> payload(2 * blocks * 128);
        std::vector<Factors> meta(2 * blocks * 8);
        std::vector<Scales> scales(2 * blocks);
        Packed p{payload.data(), meta.data(), scales.data()};
        for (int b = 0; b < blocks; ++b)
            for (int r = 0; r < 2; ++r)
                p.put(2 * b + r, source[r * blocks + b]);
        for (int i = 0; i < blocks * 2; ++i) {
            auto w = p.unpack(i);
            assert(!memcmp(&w, &source[(i % 2) * blocks + i / 2], sizeof(w)));
        }
    }
    assert(fgetc(f) == EOF);
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc == 2)
        real_rows(argv[1]);
    check_generation();
    assert(tensors().size() == 731);
    assert(tensor("output_norm.weight").offset + hidden * 4 == file_bytes);
    reject([] { tensor("blk.52.attn_q.weight"); });
    for (int u : {1, 5, 64, 511, 512})
        check_ring(8193, u);
    check_ring(7, 7);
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
            assert(corrected(w.d, w.dmin, factors(w, g), x, dot) == ref);
        }
    }
}
