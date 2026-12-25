#include "dispatch.hpp"
#include <cassert>
#include <set>

using namespace muse;
int main() {
    std::set<std::string> ids;
    Request r{1,6656,4096,gemv_layout,gemv_dtype,16,16,16,16,16};
    for (size_t i = 0; i < tuning.size(); ++i) {
        auto key = candidate_id(tuning[i]);
        assert(ids.insert(key).second);
        assert(dispatch_index(key, r) == i);
    }
    assert(ids.contains("gemv.grouped.tile32.v1@128-u4-p2"));
    assert(ids.contains("gemv.grouped.tile16.v1@64"));
    assert(dispatch_index("gemv.grouped.tile32.v1@128-u2-p3", r) == 0);
    assert(dispatch_index("gemv.bf16_lut.v0", r) == 0);
    r.codes = 4;
    assert(dispatch_index(tile8.id, r) == 0);
    r.layout = "unsupported";
    bool rejected = false;
    try {
        dispatch_index(meta_kernel.id, r);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    assert(rejected);
}
