"""Unit tests for tools.dflash_ref conv clamping, BF16 rounding, and brute-force selector."""

import unittest
import numpy as np

from tools.dflash_ref import (
    apply_dynamic_conv2,
    candidate_selector_greedy,
    round_bf16,
)


class DFlashRefUnitTest(unittest.TestCase):
    def test_conv2_clamps_tap1_at_block_start(self):
        m, h = 4, 32
        rng = np.random.default_rng(7)
        x = round_bf16(rng.normal(size=(m, h)).astype(np.float32))
        base = round_bf16(rng.normal(size=(2, h)).astype(np.float32))
        k_proj = round_bf16(rng.normal(size=(m, 2, h // 16)).astype(np.float32))

        full = apply_dynamic_conv2(x, base, k_proj, group_size=16)
        # Token 0 must ignore previous state (only tap 0 contributes)
        k0_t0 = round_bf16(base[0] + np.repeat(k_proj[0, 0], 16))
        expected_t0 = round_bf16(x[0] * k0_t0)
        np.testing.assert_allclose(full[0], expected_t0, rtol=0, atol=0)

        # Reset / truncated length=1 behaves identically for token 0
        single = apply_dynamic_conv2(x[:1], base, k_proj[:1], group_size=16)
        np.testing.assert_allclose(single[0], expected_t0, rtol=0, atol=0)

    def test_candidate_selector_vs_bruteforce_and_tiebreak(self):
        vocab = 12
        rank = 8
        slots = 3
        top_k = 4
        anchor = 5
        rng = np.random.default_rng(42)

        logits = rng.normal(size=(slots, vocab)).astype(np.float32)
        h_sel = rng.normal(size=(slots, rank)).astype(np.float32)
        pred_cb = rng.normal(size=(vocab, rank)).astype(np.float32)
        succ_cb = rng.normal(size=(vocab, rank)).astype(np.float32)

        selected, cand_ids, unary = candidate_selector_greedy(
            anchor, logits, h_sel, pred_cb, succ_cb, top_k=top_k
        )

        # Independent brute-force per-slot verification
        prev = anchor
        for s in range(slots):
            top = sorted(range(vocab), key=lambda tid: (-float(logits[s, tid]), tid))[:top_k]
            self.assertEqual(cand_ids[s].tolist(), top)
            best_score = -1e30
            best_tid = -1
            for tid in top:
                sc = float(logits[s, tid]) + float(np.dot(pred_cb[prev] * h_sel[s], succ_cb[tid]))
                if sc > best_score:
                    best_score = sc
                    best_tid = tid
            self.assertEqual(selected[s], best_tid)
            prev = selected[s]

        # Exact tie-break determinism: equal scores -> higher unary logit -> smaller tid
        tied_logits = np.zeros((1, 4), dtype=np.float32)
        tied_logits[0, 2] = 1.0
        tied_logits[0, 1] = 1.0
        zero_cb = np.zeros((4, 4), dtype=np.float32)
        zero_h = np.zeros((1, 4), dtype=np.float32)
        chosen, cids, _ = candidate_selector_greedy(0, tied_logits, zero_h, zero_cb, zero_cb, top_k=2)
        self.assertEqual(cids[0].tolist(), [1, 2])
        self.assertEqual(chosen[0], 1)


if __name__ == "__main__":
    unittest.main()
