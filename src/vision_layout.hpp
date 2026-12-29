#pragma once
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace muse::vision {
constexpr int max_images = 4, max_tokens = 4096, token_bytes = 28 * 28 * 3;

struct Frame {
    int cols, rows;
    const uint8_t *data;
    int tokens() const { return cols * rows; }
};

// RGB8 frames prefixed with two little-endian uint16 merged-grid dimensions.
inline std::vector<Frame> frames(std::span<const uint8_t> bytes) {
    std::vector<Frame> result;
    while (!bytes.empty()) {
        if (bytes.size() < 4 || result.size() == max_images)
            throw std::invalid_argument("invalid vision frame header");
        unsigned x = bytes[0] | unsigned(bytes[1]) << 8;
        unsigned y = bytes[2] | unsigned(bytes[3]) << 8;
        bytes = bytes.subspan(4);
        if (!x || !y || x*y > max_tokens || bytes.size() < x*y*token_bytes)
            throw std::invalid_argument("invalid vision frame dimensions");
        result.push_back({int(x), int(y), bytes.data()});
        bytes = bytes.subspan(x*y*token_bytes);
    }
    return result;
}
} // namespace muse::vision
