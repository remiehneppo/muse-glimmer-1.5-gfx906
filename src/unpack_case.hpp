#pragma once
#include "w4_layout.hpp"
#include <bit>
#include <stdexcept>
#include <string>
#include <vector>

namespace muse {
static_assert(std::endian::native == std::endian::little);
constexpr unsigned guard_words = 16, unpack_threads = 128;
constexpr unsigned unpack_blocks(unsigned words, unsigned width) {
    return (words + width * unpack_threads - 1) / (width * unpack_threads);
}

struct UnpackCase {
    std::vector<uint32_t> input;
    std::vector<Codes8> output;

    explicit UnpackCase(unsigned words) : input(words), output(words + 2 * guard_words) {
        if (!words || words % 32 || reinterpret_cast<uintptr_t>(input.data()) % 16)
            throw std::invalid_argument("invalid W4 group or alignment");
        // Cycle through every byte at each position, vary the pattern between tiles.
        for (unsigned i = 0; i < words; ++i)
            for (unsigned b = 0; b < 4; ++b)
                input[i] |= uint32_t(uint8_t(i * (2 * b + 1) + b * 53 + i / 256)) << (8 * b);
    }

    void verify(bool store_only = false) const {
        auto bytes = reinterpret_cast<const unsigned char *>(output.data());
        constexpr size_t pad = guard_words * sizeof(Codes8);
        size_t payload = input.size() * sizeof(Codes8);
        for (size_t i = 0; i < pad; ++i)
            if (bytes[i] != 0xff || bytes[pad + payload + i] != 0xff)
                throw std::runtime_error("unpack guard corrupted");
        for (size_t i = 0; i < input.size(); ++i)
            for (unsigned j = 0; j < 8; ++j) {
                auto packed = reinterpret_cast<const unsigned char *>(&input[i]);
                unsigned code = store_only ? 0 : (packed[j % 4] >> (4 * (j / 4))) & 15;
                if (bytes[pad + 8 * i + j] != code)
                    throw std::runtime_error("unpack mismatch at column index " +
                                             std::to_string(i * 8 + j));
            }
    }
};
} // namespace muse
