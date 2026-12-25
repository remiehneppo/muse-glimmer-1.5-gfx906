#include "tuning.hpp"
#include <cassert>
#include <set>
#include <tuple>

using namespace muse;
int main() {
    for (auto shape : shapes) {
        Request r{1, shape.n, shape.k, gemv_layout, gemv_dtype, 16, 16, 16, 16, 16};
        std::set<std::tuple<std::string_view, unsigned, unsigned, unsigned>> ids;
        for (auto c : tuning) {
            assert(reject_config(c, r, 64, 256, 256).empty());
            assert(ids.emplace(c.kernel.id, c.threads, c.unroll, c.prefetch).second);
            assert(!reject_config(c, r, 32, 256, 256).empty());
            assert(!reject_config(c, r, 64, 65537, 256).empty());
            assert(!reject_config(c, r, 64, 0, c.threads - 1).empty());
        }
        assert(ids.size() == 24 && tuning.front().kernel == meta_kernel);
        assert(!reject_config({lut_kernel, 256}, r, 64, 256, 256).empty());
        assert(!reject_config({tile8, 128, 2}, r, 64, 0, 256).empty());
        assert(!reject_config({tile8, 128, 1, 2}, r, 64, 0, 256).empty());
        for (auto bad : {Config{tile32, 128, 3, 0}, Config{tile32, 128, 1, 3},
                         Config{tile32, 64, 2, 1}, Config{tile32, 256, 4, 2}})
            assert(!reject_config(bad, r, 64, 0, 256).empty());
        r.codes = 8;
        assert(!reject_config({tile8}, r, 64, 0, 256).empty());
        assert(reject_config({tile16}, r, 64, 0, 256).empty());
    }
}
