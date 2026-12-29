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

    static_assert(dflash_expired_prefix(32768, 512, 2048, true) == 30720);
    static_assert(dflash_expired_prefix(32768, 512, 2048, false) == 0);
    static_assert(dflash_expired_prefix(2048, 512, 2048, true) == 0);
    static_assert(dflash_expired_prefix(2559, 512, 2048, true) == 0);
    static_assert(dflash_expired_prefix(2560, 512, 2048, true) == 512);
    static_assert(dflash_expired_prefix(2577, 512, 2048, true) == 512);
    static_assert(dflash_expired_prefix(1, 64, 2048, true) == 0);
    static_assert(dflash_expired_prefix(4097, 192, 2048, true) == 1920);

    static_assert(dflash_expired_prefix(8192, 512, 2048, true, 0, 4096) == 2048);
    static_assert(dflash_expired_prefix(8192, 512, 2048, true, 4096, 4096) == 2048);
    static_assert(dflash_expired_prefix(8192, 512, 2048, true, 2047, 4096) == 512);
    static_assert(dflash_expired_prefix(8192, 512, 2048, true, 2048, 4096) == 0);
    static_assert(dflash_expired_prefix(8192, 512, 2048, true, 1, 512) == 0);
    static_assert(dflash_expired_prefix(8192, 512, 2048, true, 0, 2147483647) == 6144);

    // The optional tail snapshot must already have 2048 valid assistant rows.
    static_assert(dflash_expired_prefix(2560, 512, 2048, true, 512, 4096, true) == 0);
    static_assert(dflash_expired_prefix(2561, 512, 2048, true, 511, 4096, true) == 512);
    static_assert(dflash_expired_prefix(4096, 512, 2048, true, 0, 4096, true) == 1536);
    static_assert(dflash_expired_prefix(4096, 512, 2048, true, 2048, 4096, true) == 0);
    static_assert(dflash_expired_prefix(512, 512, 2048, true, 0, 4096, true) == 0);

    // Verify assistant GQA-4 split-K selection boundaries
    assert(dflash_attn_splits(1) == 1);
    assert(dflash_attn_splits(128) == 1);
    assert(dflash_attn_splits(129) == 8);
    assert(dflash_attn_splits(1024) == 8);
    assert(dflash_attn_splits(1025) == 16);
    assert(dflash_attn_splits(2064) == 16);

    // Verify AdaptiveDraftPolicy hysteresis and 16 -> 8 -> 4 -> bypass -> 4 -> 8 -> 16 transitions
    {
        AdaptiveDraftPolicy pol(16);
        assert(pol.current_block() == 16 && !pol.in_bypass());
        // Hysteresis: single low cycle must not switch immediately.
        pol.observe(0);
        assert(pol.current_block() == 16);
        // Second low cycle triggers 16 -> 8 with rescaled EMA.
        pol.observe(0);
        assert(pol.current_block() == 8 && pol.transitions == 1);
        assert(pol.ema > 0.38f && pol.ema < 0.43f);

        pol.observe(0);
        assert(pol.current_block() == 8);
        pol.observe(0);
        assert(pol.current_block() == 4 && pol.transitions == 2);

        pol.observe(0);
        assert(pol.current_block() == 4 && !pol.in_bypass());
        pol.observe(0);
        assert(pol.in_bypass() && pol.bypass_remaining == AdaptiveDraftPolicy::kBypassSteps);
        assert(pol.bypass_bursts == 1 && pol.transitions == 3);

        for (int i = 0; i < AdaptiveDraftPolicy::kBypassSteps - 1; ++i) {
            pol.consume_bypass_step();
            assert(pol.in_bypass());
        }
        pol.consume_bypass_step();
        assert(!pol.in_bypass() && pol.current_block() == 4 && pol.transitions == 4);

        // High acceptance climbs back 4 -> 8 -> 16.
        pol.observe(3);
        assert(pol.current_block() == 4);
        pol.observe(3);
        assert(pol.current_block() == 8 && pol.transitions == 5);
        pol.observe(7);
        assert(pol.current_block() == 8);
        pol.observe(7);
        assert(pol.current_block() == 16 && pol.transitions == 6);

        // Sustained high acceptance stays at 16.
        pol.observe(12);
        pol.observe(12);
        pol.observe(15);
        assert(pol.current_block() == 16 && !pol.in_bypass());
    }

    std::cout << "dflash host tests PASS\n";
    return 0;
}
