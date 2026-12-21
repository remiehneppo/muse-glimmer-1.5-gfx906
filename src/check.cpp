#include "model.hpp"
#include <iostream>
int main(int argc, char **argv) try {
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
