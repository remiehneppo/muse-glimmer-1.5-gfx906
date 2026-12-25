#include "down_case.hpp"
using namespace muse;

int main(int argc, char **argv) try {
    if (argc != 2) throw std::invalid_argument("expected down case");
    DownCase c(argv[1]);
    std::ostringstream log;
    for (auto mode : modes) {
        auto down = mode == Meta ? c.meta : c.in.emulate(mode);
        c.report(mode, down, down_cpu(down, c.weight, c.residual), log);
        log << ",\"backend\":\"cpu\"}\n";
    }
    std::cout << log.str();
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
