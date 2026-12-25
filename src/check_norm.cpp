#include "norm_case.hpp"

int main() try {
    muse::cases([](const muse::NormCase &c, std::ostream &log) {
        c.report(c.emulate(), log);
    });
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
