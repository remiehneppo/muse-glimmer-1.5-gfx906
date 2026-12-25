#include "ffn_case.hpp"
using namespace muse;

int main(int argc, char **argv) try {
    if (argc != 3) throw std::invalid_argument("expected gate/up and down cases");
    FfnCase c(argv[1], argv[2]);
    std::ostringstream log;
    auto meta = c.emulate<Meta>();
    auto grouped = c.emulate<Grouped>();
    auto lut = c.emulate<Lut>();
    compare_ffn(meta, lut);
    for (auto mode : modes) {
        c.report(mode, mode == Meta ? meta : mode == Lut ? lut : grouped, log);
        log << ",\"backend\":\"cpu\"}\n";
    }
    std::cout << log.str();
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
