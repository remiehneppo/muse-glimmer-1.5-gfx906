#include "swiglu.hpp"

int main() try {
    muse::swi_cases([](const muse::SwiCase &c, std::ostream &log) {
        c.verify(c.emulate(false), c.emulate(true), log);
        log << ",\"backend\":\"cpu\"";
    });
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
