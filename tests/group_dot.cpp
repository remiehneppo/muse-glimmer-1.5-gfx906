#include "group_dot.hpp"
#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

static_assert(std::endian::native == std::endian::little);
static_assert(std::is_same_v<decltype(muse::reference_dot(std::declval<const uint32_t *>(),
                                                          std::declval<const int8_t *>())),
                             int32_t>);
static_assert(std::is_same_v<
              decltype(muse::lane_dot(std::declval<uint32_t>(), std::declval<uint32_t>(),
                                      std::declval<uint32_t>())),
              int32_t>);

namespace {
constexpr size_t kGroupCols = 256;
constexpr size_t kGroupWords = 32;
constexpr size_t kGroups = 78;

uint32_t pack_a4(const int8_t *p) {
    return uint32_t{static_cast<uint8_t>(p[0])} | (uint32_t{static_cast<uint8_t>(p[1])} << 8) |
           (uint32_t{static_cast<uint8_t>(p[2])} << 16) |
           (uint32_t{static_cast<uint8_t>(p[3])} << 24);
}

uint32_t pack_a4(int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
    return uint32_t{static_cast<uint8_t>(b0)} | (uint32_t{static_cast<uint8_t>(b1)} << 8) |
           (uint32_t{static_cast<uint8_t>(b2)} << 16) |
           (uint32_t{static_cast<uint8_t>(b3)} << 24);
}

uint32_t repeat_byte(uint8_t v) { return uint32_t{v} * 0x01010101u; }

int32_t expected_lane(uint32_t word, uint32_t a0, uint32_t a1) {
    int32_t sum = 0;
    for (int b = 0; b < 4; ++b) {
        const auto lo = static_cast<int32_t>((word >> (8 * b)) & 0x0fu);
        const auto hi = static_cast<int32_t>((word >> (8 * b + 4)) & 0x0fu);
        const auto x0 = static_cast<int32_t>(static_cast<int8_t>((a0 >> (8 * b)) & 0xffu));
        const auto x1 = static_cast<int32_t>(static_cast<int8_t>((a1 >> (8 * b)) & 0xffu));
        sum += lo * x0 + hi * x1;
    }
    return sum;
}

std::array<uint32_t, kGroupWords> pack_group(const std::array<uint8_t, kGroupCols> &q) {
    std::array<uint32_t, kGroupWords> words{};
    for (size_t lane = 0; lane < kGroupWords; ++lane) {
        uint32_t w = 0;
        for (size_t b = 0; b < 4; ++b) {
            const uint32_t lo = uint32_t{q[lane * 8 + b]} & 0x0fu;
            const uint32_t hi = uint32_t{q[lane * 8 + 4 + b]} & 0x0fu;
            w |= (lo | (hi << 4)) << (8 * b);
        }
        words[lane] = w;
    }
    return words;
}

int32_t expected_group(const std::array<uint8_t, kGroupCols> &q,
                       const std::array<int8_t, kGroupCols> &a) {
    int32_t sum = 0;
    for (size_t i = 0; i < kGroupCols; ++i)
        sum += static_cast<int32_t>(q[i]) * static_cast<int32_t>(a[i]);
    return sum;
}

void check_group(const std::array<uint8_t, kGroupCols> &q,
                 const std::array<int8_t, kGroupCols> &a) {
    const auto words = pack_group(q);
    const int32_t oracle = expected_group(q, a);
    const int32_t got_ref = muse::reference_dot(words.data(), a.data());
    assert(got_ref == oracle);

    int32_t lane_sum = 0;
    for (size_t lane = 0; lane < kGroupWords; ++lane) {
        const uint32_t a0 = pack_a4(a.data() + lane * 8);
        const uint32_t a1 = pack_a4(a.data() + lane * 8 + 4);
        const int32_t got_lane = muse::lane_dot(words[lane], a0, a1);
        assert(got_lane == expected_lane(words[lane], a0, a1));
        lane_sum += got_lane;
    }
    assert(lane_sum == oracle);
}

uint64_t next_u64(uint64_t &state) {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

void test_lane_extremes_and_mapping() {
    // Zero cases.
    assert(muse::lane_dot(0u, 0u, 0u) == 0);
    assert(muse::lane_dot(0xffffffffu, 0u, 0u) == 0);
    assert(muse::lane_dot(0u, 0x80808080u, 0x80808080u) == 0);
    assert(muse::lane_dot(0u, 0x7f7f7f7fu, 0x7f7f7f7fu) == 0);

    // Extremes and unsigned nibble verification (q in 0..15, not -8..7).
    assert(muse::lane_dot(0xffffffffu, 0x7f7f7f7fu, 0x7f7f7f7fu) == 8 * 15 * 127);
    assert(muse::lane_dot(0xffffffffu, 0x80808080u, 0x80808080u) == 8 * 15 * -128);
    assert(muse::lane_dot(0xffffffffu, 0xffffffffu, 0xffffffffu) == 8 * 15 * -1);
    assert(muse::lane_dot(0x88888888u, 0x01010101u, 0x01010101u) == 8 * 8 * 1);
    assert(muse::lane_dot(0x88888888u, 0x80808080u, 0x80808080u) == 8 * 8 * -128);
    assert(muse::lane_dot(0x11111111u, 0x80808080u, 0x80808080u) == 8 * 1 * -128);

    // Asymmetric low vs high nibbles and alternating activations.
    assert(muse::lane_dot(0x0f0f0f0fu, 0x80808080u, 0x7f7f7f7fu) == 4 * 15 * -128);
    assert(muse::lane_dot(0xf0f0f0f0u, 0x80808080u, 0x7f7f7f7fu) == 4 * 15 * 127);
    assert(muse::lane_dot(0x0f0f0f0fu, pack_a4(127, -128, 127, -128), pack_a4(-1, 1, -1, 1)) ==
           -30);
    assert(muse::lane_dot(0xf0f0f0f0u, pack_a4(127, -128, 127, -128), pack_a4(-1, 1, -1, 1)) ==
           0);
    assert(muse::lane_dot(0x5a5a5a5au, pack_a4(1, -1, 1, -1), pack_a4(-1, 1, -1, 1)) == 0);
    assert(muse::lane_dot(0xa5a5a5a5u, pack_a4(1, -2, 3, -4), pack_a4(-5, 6, -7, 8)) == 10);

    // Exact bit-position mapping: 4 low nibbles then 4 high nibbles.
    const std::array<int8_t, 8> a_vals{3, -5, 7, -11, 13, -17, 19, -23};
    const uint32_t a0 = pack_a4(a_vals.data());
    const uint32_t a1 = pack_a4(a_vals.data() + 4);
    for (int col = 0; col < 8; ++col) {
        const int shift = (col % 4) * 8 + (col / 4) * 4;
        for (int q = 0; q < 16; ++q) {
            const uint32_t word = static_cast<uint32_t>(q) << shift;
            assert(muse::lane_dot(word, a0, a1) ==
                   q * static_cast<int32_t>(a_vals[static_cast<size_t>(col)]));
        }
    }

    // Check explicit mixed-byte vectors for cross-byte carry/mask issues.
    const std::array<uint32_t, 8> words{0x01234567u, 0x89abcdefu, 0xfedcba98u, 0x76543210u,
                                        0x0f0f0f0fu, 0xf0f0f0f0u, 0x55aa55aau, 0xaa55aa55u};
    const std::array<uint32_t, 6> acts{0x00000000u, 0x80808080u, 0x7f7f7f7fu,
                                       0xffffffffu, 0x7f807f80u, 0x807f807fu};
    for (uint32_t w : words)
        for (uint32_t x0 : acts)
            for (uint32_t x1 : acts)
                assert(muse::lane_dot(w, x0, x1) == expected_lane(w, x0, x1));
}

void test_lane_exhaustive_bytes() {
    // Exhaustive byte patterns (0..255) paired with all signed bytes (-128..127)
    // in each of the 4 byte slots, for both low (a0) and high (a1) halves.
    for (int b = 0; b < 4; ++b) {
        const int shift = b * 8;
        for (int wb = 0; wb < 256; ++wb) {
            const uint32_t word = static_cast<uint32_t>(wb) << shift;
            const int32_t lo = wb & 0x0f;
            const int32_t hi = (wb >> 4) & 0x0f;
            for (int x = -128; x <= 127; ++x) {
                const uint32_t ax = uint32_t{static_cast<uint8_t>(x)} << shift;
                assert(muse::lane_dot(word, ax, 0u) == lo * x);
                assert(muse::lane_dot(word, 0u, ax) == hi * x);
                assert(muse::lane_dot(word, ax, ax) == (lo + hi) * x);
            }
        }
    }

    // Repeated byte patterns across all 4 bytes simultaneously to detect
    // cross-lane bleed, sign-extension carries, or missing 0x0f0f0f0f masks.
    for (int wb = 0; wb < 256; ++wb) {
        const uint32_t word = repeat_byte(static_cast<uint8_t>(wb));
        const int32_t lo = wb & 0x0f;
        const int32_t hi = (wb >> 4) & 0x0f;
        for (int x = -128; x <= 127; ++x) {
            const auto b0 = static_cast<uint8_t>(x);
            const auto b1 = static_cast<uint8_t>(~x);
            const uint32_t a0 = repeat_byte(b0);
            const uint32_t a1 = repeat_byte(b1);
            const int32_t x0 = static_cast<int8_t>(b0);
            const int32_t x1 = static_cast<int8_t>(b1);
            assert(muse::lane_dot(word, a0, a1) == 4 * (lo * x0 + hi * x1));
        }
    }
}

void test_group_patterns() {
    std::array<uint8_t, kGroupCols> q{};
    std::array<int8_t, kGroupCols> a{};
    q.fill(15);
    for (int x : {-128, -127, -1, 0, 127}) {
        a.fill(static_cast<int8_t>(x));
        check_group(q, a);
    }
    for (size_t col = 0; col < kGroupCols; ++col) {
        q.fill(0);
        a.fill(0);
        q[col] = 13;
        a[col] = -117;
        check_group(q, a);
    }
    uint64_t rng = 0x243f6a8885a308d3ull;
    for (size_t g = 0; g < kGroups; ++g) {
        for (size_t i = 0; i < kGroupCols; ++i) {
            q[i] = next_u64(rng) & 15;
            a[i] = g == 0 ? (i % 2 ? 127 : -127) : static_cast<int8_t>(next_u64(rng));
        }
        check_group(q, a);
    }
}
} // namespace

int main() {
    test_lane_extremes_and_mapping();
    test_lane_exhaustive_bytes();
    test_group_patterns();
}
