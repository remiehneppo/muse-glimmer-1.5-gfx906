#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace muse {
struct Timing {
    double p50, p95;
};

struct Error {
    double rel_l2, max_abs;
};

inline Timing timing(const std::vector<double> &us) {
    if (us.empty())
        throw std::invalid_argument("empty timing samples");
    for (double sample : us)
        if (!std::isfinite(sample) || sample <= 0.0)
            throw std::invalid_argument("timing samples must be positive and finite");

    std::vector<double> sorted = us;
    std::sort(sorted.begin(), sorted.end());

    auto percentile = [&](double q) {
        double pos = q * static_cast<double>(sorted.size() - 1);
        auto lo = static_cast<std::size_t>(pos);
        auto hi = std::min(lo + 1, sorted.size() - 1);
        if (lo == hi)
            return sorted[lo];
        return std::lerp(sorted[lo], sorted[hi], pos - static_cast<double>(lo));
    };

    return {percentile(0.50), percentile(0.95)};
}

inline Error error(const std::vector<float> &actual, const std::vector<float> &expected) {
    if (actual.empty() || actual.size() != expected.size())
        throw std::invalid_argument("error inputs must be non-empty and have equal length");

    double diff_sq = 0.0;
    double ref_sq = 0.0;
    double max_abs = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]))
            throw std::invalid_argument("error inputs must be finite");
        double a = static_cast<double>(actual[i]);
        double e = static_cast<double>(expected[i]);
        double diff = a - e;
        double abs_diff = std::abs(diff);
        if (abs_diff > max_abs)
            max_abs = abs_diff;
        diff_sq += diff * diff;
        ref_sq += e * e;
    }

    double rel_l2 = ref_sq == 0.0 ? max_abs : std::sqrt(diff_sq / ref_sq);
    return {rel_l2, max_abs};
}

inline std::string json_string(std::string_view text) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(text.size() + 2);
    out.push_back('"');
    for (char raw : text) {
        auto c = static_cast<unsigned char>(raw);
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (c < 0x20) {
                out += "\\u00";
                out.push_back(hex[c >> 4]);
                out.push_back(hex[c & 0x0f]);
            } else {
                out.push_back(static_cast<char>(c));
            }
            break;
        }
    }
    out.push_back('"');
    return out;
}
} // namespace muse
