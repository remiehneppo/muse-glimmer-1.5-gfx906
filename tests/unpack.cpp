#include "w4_layout.hpp"
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <type_traits>

static_assert(std::is_same_v<decltype(muse::unpack_word(uint32_t{}).lo), uint32_t>);
static_assert(std::is_same_v<decltype(muse::unpack_word(uint32_t{}).hi), uint32_t>);

namespace {
struct Expected {
    uint32_t lo;
    uint32_t hi;
};

Expected oracle(uint32_t w) {
    std::array<uint8_t, 4> lo{};
    std::array<uint8_t, 4> hi{};
    for (size_t i = 0; i < 4; ++i) {
        const auto byte = static_cast<uint8_t>((w >> (8 * i)) & 0xffu);
        lo[i] = static_cast<uint8_t>(byte % 16u);
        hi[i] = static_cast<uint8_t>(byte / 16u);
    }
    auto pack = [](const std::array<uint8_t, 4> &b) {
        return uint32_t{b[0]} | (uint32_t{b[1]} << 8) | (uint32_t{b[2]} << 16) |
               (uint32_t{b[3]} << 24);
    };
    return {pack(lo), pack(hi)};
}

void check(uint32_t w) {
    const auto got = muse::unpack_word(w);
    const auto want = oracle(w);
    assert(got.lo == want.lo);
    assert(got.hi == want.hi);
}

uint64_t next_u64(uint64_t &state) {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
} // namespace

int main() {
    // Extremes and lane-isolation sanity checks.
    const auto zero = muse::unpack_word(0x00000000u);
    assert(zero.lo == 0x00000000u && zero.hi == 0x00000000u);
    const auto ones = muse::unpack_word(0xffffffffu);
    assert(ones.lo == 0x0f0f0f0fu && ones.hi == 0x0f0f0f0fu);
    const auto low_only = muse::unpack_word(0x0f0f0f0fu);
    assert(low_only.lo == 0x0f0f0f0fu && low_only.hi == 0x00000000u);
    const auto high_only = muse::unpack_word(0xf0f0f0f0u);
    assert(high_only.lo == 0x00000000u && high_only.hi == 0x0f0f0f0fu);

    // Every byte pattern 0x00..0xff in every byte position with neighbors.
    constexpr std::array<uint32_t, 3> kNeighbors = {0x00000000u, 0xffffffffu, 0xa53c69e1u};
    for (uint32_t base : kNeighbors) {
        for (unsigned pos = 0; pos < 4; ++pos) {
            const uint32_t clear = ~(0xffu << (8 * pos));
            for (unsigned byte = 0; byte < 256; ++byte)
                check((base & clear) | (byte << (8 * pos)));
        }
    }

    // Hand-picked mixed words and deterministic random words.
    constexpr std::array<uint32_t, 12> kMixed = {
        0x76543210u, 0xfedcba98u, 0x01234567u, 0x89abcdefu, 0x5a5aa5a5u, 0x1f2e3d4cu,
        0xf00f0ff0u, 0x08040201u, 0x80402010u, 0xdeadbeefu, 0x12345678u, 0xa53c69e1u,
    };
    for (uint32_t w : kMixed)
        check(w);

    uint64_t rng = 0x20261225u;
    for (int i = 0; i < 1024; ++i)
        check(static_cast<uint32_t>(next_u64(rng)));
}
