#include "dflash_kernels.hpp"
#include <cassert>
#include <iostream>

int main() {
    using namespace muse;
    // Verify deterministic candidate comparator tie-breaks cleanly
    assert(dflash_cand_better(2.0f, 100, 1.0f, 1));
    assert(!dflash_cand_better(1.0f, 1, 2.0f, 100));
    assert(dflash_cand_better(1.5f, 10, 1.5f, 20));
    assert(!dflash_cand_better(1.5f, 20, 1.5f, 10));

    // Verify SWA-2048 ring wrap arithmetic
    assert(dflash_ring_slot(0, 2048) == 0);
    assert(dflash_ring_slot(2047, 2048) == 2047);
    assert(dflash_ring_slot(2048, 2048) == 0);
    assert(dflash_ring_slot(2055, 2048) == 7);

    std::cout << "dflash host tests PASS\n";
    return 0;
}
