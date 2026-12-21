// CPU replay for K03 and the diagnostic wire format. No HIP dependency.
#include "trace.hpp"
#include "model.hpp"
#include "quant.hpp"
#include <cmath>
#include <iostream>
#include <vector>

using namespace muse;

static A8 encode_group(const float *x) {
    float peak = 0;
    for (int i = 0; i < 32; ++i) {
        if (!std::isfinite(x[i]))
            throw std::invalid_argument("nonfinite input");
        peak = std::max(peak, std::abs(x[i]));
    }
    A8 a{};
    if (!peak)
        return a;
    float scale = peak / 127;
    a.dx = _Float16(scale);
    if (!std::isfinite(float(a.dx)) || a.dx == 0)
        throw std::invalid_argument("unrepresentable scale");
    for (int i = 0; i < 32; ++i) {
        a.codes[i] = int8_t(std::clamp(std::round(x[i] / scale), -127.f, 127.f));
        a.sum += a.codes[i];
    }
    return a;
}

int main() try {
    int layer, start, rows;
    while (std::cin.peek() != EOF) {
        if (!(std::cin >> layer >> start >> rows) || std::cin.get() != '\n' || layer < 0 ||
            layer >= layers || start < 0 || start >= max_context || rows < 1 || rows > 512)
            throw std::invalid_argument("invalid chunk");
        auto emit = [&](std::string name, int width, bool quant = false) {
            name = "blk." + std::to_string(layer) + "." + name;
            std::vector<float> data(rows * width);
            if (!std::cin.read(reinterpret_cast<char *>(data.data()), data.size() * sizeof(float)))
                throw std::runtime_error("truncated input");
            write_record(std::cout, name, start, rows, std::as_bytes(std::span(data)));
            if (quant) {
                std::vector<A8> packed(data.size() / 32);
                for (size_t j = 0; j < packed.size(); ++j)
                    packed[j] = encode_group(data.data() + 32 * j);
                write_record(std::cout, name + ".a8", start, rows, std::as_bytes(std::span(packed)));
            }
        };
        emit("q", 4096);
        emit("k", 256);
        emit("v", 256);
        emit("b", hidden, true);
        emit("z", ffn, true);
        emit("x", hidden);
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
