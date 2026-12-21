#pragma once
#include "attention.hpp"
#include "quant.hpp"
#include <bit>
#include <string>

namespace muse {
constexpr int winner_groups = (vocab + 255) / 256;
constexpr size_t weight_bytes = file_bytes - header_bytes, staging_bytes = 8 << 20;

struct alignas(8) Rotation {
    float x, y;
};
struct Partial {
    float peak, mass, value[128];
};
struct Candidate {
    float score;
    int id;
};
static_assert(sizeof(Rotation) == 8 && sizeof(Partial) == 520 && sizeof(Candidate) == 8);

struct Workspace {
    float *x, *u, *q, *k, *v, *g, *att, *gate, *up, *logits;
    A8 *a;
    Rotation *rope;
    Partial *partial;
    Candidate *winners;
    int *ids, *status;

    // Relative to the aligned scratch base. Null base only measures the arena.
    size_t layout(const Plan &p, uint8_t *base = nullptr) {
        size_t offset = 0;
        auto take = [&]<class T>(T *&ptr, size_t n) {
            ptr = base ? reinterpret_cast<T *>(base + offset) : nullptr;
            offset = (offset + n * sizeof(T) + 255) & ~size_t(255);
        };
        int m = p.chunk;
        take(x, m * hidden);
        take(u, m * hidden);
        take(a, m * ffn / 32);
        take(rope, m * 64);
        take(ids, p.capacity);
        take(status, 2);

        // One stream. The output projection consumes attention before FFN starts.
        // The final head runs after the last FFN and only needs x, u and a.
        size_t start = offset;
        take(q, m * 4096);
        take(k, m * 256);
        take(v, m * 256);
        take(g, m * 4096);
        take(att, m * 4096);
        take(partial, decode_splits(p.capacity - 1) * 32);
        size_t attention_end = offset;

        offset = start;
        take(gate, m * ffn);
        take(up, m * ffn);
        size_t ffn_end = offset;

        offset = start;
        take(logits, vocab);
        take(winners, winner_groups);
        return std::max({attention_end, ffn_end, offset});
    }
};

struct Allocation {
    size_t scratch_offset, scratch_bytes;
    explicit Allocation(const Plan &p)
        : scratch_offset((weight_bytes + p.kv_bytes() + 255) & ~size_t(255)),
          scratch_bytes(Workspace{}.layout(p)) {}
    size_t bytes() const { return scratch_offset + scratch_bytes; }
};

// Keep capacity and cache precision fixed even if the allocator rejects a request.
inline Plan smaller_chunk(const Plan &p) {
    if (p.chunk == 1)
        throw std::invalid_argument("no smaller chunk");
    return Plan(p.capacity, int(std::bit_floor(unsigned(p.chunk - 1))), p.cache);
}
inline Plan fit(Plan p, size_t available) {
    while (Allocation(p).bytes() > available) {
        if (p.chunk == 1)
            throw std::runtime_error("VRAM allocation failed, need " +
                                     std::to_string(Allocation(p).bytes()) + " bytes, available " +
                                     std::to_string(available));
        p = smaller_chunk(p);
    }
    return p;
}
} // namespace muse
