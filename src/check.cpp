#include "workspace.hpp"
#include <charconv>
#include <iostream>

using namespace muse;
template <class T> T number(std::string_view s) {
    T n;
    auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (ec != std::errc{} || end != s.data() + s.size())
        throw std::invalid_argument("expected integer");
    return n;
}

static void report(const Plan &p, std::string_view mode) {
    Allocation a(p);
    std::cout << "{\"capacity\":" << p.capacity << ",\"chunk\":" << p.chunk << ",\"cache\":\"" << mode
              << "\",\"ring\":" << p.ring << ",\"weights\":" << weight_bytes
              << ",\"kv_local\":" << 39 * p.layer_bytes(0) << ",\"kv_global\":" << 13 * p.layer_bytes(3)
              << ",\"padding\":" << a.scratch_offset - weight_bytes - p.kv_bytes()
              << ",\"scratch\":" << a.scratch_bytes << ",\"device_bytes\":" << a.bytes()
              << ",\"host_staging\":" << staging_bytes << ",\"host_hash_buffer\":" << header_bytes
              << "}\n";
}
int main(int argc, char **argv) try {
    if (argc > 1 && std::string_view(argv[1]) == "--plan") {
        if (argc != 5 && argc != 6)
            throw std::invalid_argument("usage: muse-check --plan CAPACITY CHUNK P1|QG|Q [FREE_BYTES]");
        std::string_view mode = argv[4];
        Plan p(number<int>(argv[2]), number<int>(argv[3]), parse_cache(mode));
        report(argc == 6 ? fit(p, number<size_t>(argv[5])) : p, mode);
        return 0;
    }
    if (argc > 2)
        throw std::invalid_argument("usage: muse-check [model.gguf]");
    if (argc == 2) {
        muse::Model file(argv[1]);
        std::cout << "GGUF header and full SHA256 verified\n";
    }
    std::cout << "tensors=" << muse::tensors().size()
              << " payload=" << muse::file_bytes - muse::header_bytes << '\n';
    for (auto c : {8192, 32768, 131072, 1048576}) {
        std::cout << "C=" << c << " U=512 KV bytes P1 QG Q";
        for (auto kv : {muse::Cache::P1, muse::Cache::QG, muse::Cache::Q})
            std::cout << ' ' << muse::Plan(c, 512, kv).kv_bytes();
        std::cout << '\n';
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
