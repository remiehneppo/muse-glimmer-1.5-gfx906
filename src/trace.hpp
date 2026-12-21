#pragma once
#include <cstddef>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string_view>

namespace muse {
// One ASCII header followed by exactly the stated number of little-endian bytes.
inline void write_record(std::ostream &out, std::string_view name, int pos, int rows,
                         std::span<const std::byte> bytes) {
    out << name << ' ' << pos << ' ' << rows << ' ' << bytes.size() << '\n';
    out.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
    if (!out)
        throw std::runtime_error("failed to write diagnostic trace");
}
} // namespace muse
