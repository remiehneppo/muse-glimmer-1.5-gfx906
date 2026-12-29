// Read consecutive length-prefixed dynamic RGB8 frames on stdin. Compare the full encoder,
// including host upload and RMSNorm, excluding startup, disk I/O and decode.
#include "vision.hpp"
#include <chrono>
#include <iostream>

using namespace muse;

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    require_mi50();
    vision::Encoder ref(argv[1], nullptr), a8(argv[1], nullptr, true, true);
    uint32_t length;
    while (std::cin.read(reinterpret_cast<char *>(&length), sizeof(length))) {
        if (length < 4 || length > 4 + vision::max_tokens * vision::token_bytes) return 1;
        std::vector<uint8_t> pixels(length);
        if (!std::cin.read(reinterpret_cast<char *>(pixels.data()), length)) return 1;
        auto frames = vision::frames(pixels);
        if (frames.size()!=1) return 1;
        int tokens = frames.front().tokens();
        std::vector<int> ids(tokens + 2, 200092);
        ids.front() = 200080;
        ids.back() = 200081;
        int count = tokens * vision::L;
        Buffer device;
        device.allocate(count * sizeof(float));
        std::vector<float> x(count), y(count);
        int step = 0;
        std::cout << "{\"tokens\":" << tokens << ",\"samples_ms\":[";
        for (char mode : std::string("ABABBAABBA")) {
            auto &encoder = mode == 'A' ? ref : a8;
            auto start = std::chrono::steady_clock::now();
            encoder.prepare(ids, pixels);
            encoder.apply(1, tokens, device.as<float>());
            HIP(hipDeviceSynchronize());
            double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
            if (step >= 2) std::cout << (step == 2 ? "" : ",") << ms;
            ++step;
            auto &host = mode == 'A' ? x : y;
            HIP(hipMemcpy(host.data(), device.ptr, count * sizeof(float), hipMemcpyDeviceToHost));
        }
        double xx = 0, xy = 0, yy = 0, worst = 1;
        for (int t = 0; t < tokens; ++t) {
            double a = 0, b = 0, c = 0;
            for (int j = 0; j < vision::L; ++j) {
                int i = t * vision::L + j;
                a += double(x[i]) * x[i];
                b += double(x[i]) * y[i];
                c += double(y[i]) * y[i];
            }
            double cosine = b / std::sqrt(a * c);
            if (!std::isfinite(cosine)) throw std::runtime_error("invalid embedding");
            worst = std::min(worst, cosine);
            xx += a;
            xy += b;
            yy += c;
        }
        std::cout << "],\"cosine\":" << xy / std::sqrt(xx * yy)
                  << ",\"min_token_cosine\":" << worst << "}" << std::endl;
    }
    return std::cin.gcount() == 0 ? 0 : 1;
}
