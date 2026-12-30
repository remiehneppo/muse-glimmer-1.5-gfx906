"""Unit tests for tools.dflash_ref conv clamping, BF16 rounding, and brute-force selector."""

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.dflash_ref import (
    _SafetensorsReader,
    _select_top_k,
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

    def test_select_top_k_tie_scattered(self):
        vocab = 100
        row = np.zeros(vocab, dtype=np.float32)
        for tid in [50, 60, 70, 80, 10, 20, 30, 40]:
            row[tid] = 5.0
        cand, vals = _select_top_k(row, 4)
        self.assertEqual(cand.tolist(), [10, 20, 30, 40])
        np.testing.assert_allclose(vals, np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float32))

    def test_select_top_k_nan_not_selected_ahead_of_finite(self):
        row = np.zeros(16, dtype=np.float32)
        row[0] = np.nan
        row[1] = np.nan
        row[2] = np.nan
        row[3] = 1.0
        row[4] = 2.0
        row[5] = 0.5
        cand, vals = _select_top_k(row, 3)
        self.assertEqual(set(cand.tolist()) & {0, 1, 2}, set())
        self.assertTrue(np.all(np.isfinite(vals)))
        self.assertEqual(cand.tolist(), [4, 3, 5])

    def test_candidate_selector_nan_logits(self):
        vocab = 8
        slots = 1
        rank = 4
        logits = np.zeros((slots, vocab), dtype=np.float32)
        logits[0, 0] = np.nan
        logits[0, 1] = np.nan
        logits[0, 2] = np.nan
        logits[0, 3] = 3.0
        logits[0, 4] = 2.0
        logits[0, 5] = 1.0
        h_sel = np.zeros((slots, rank), dtype=np.float32)
        zero_cb = np.zeros((vocab, rank), dtype=np.float32)
        _, cand_ids, unary = candidate_selector_greedy(0, logits, h_sel, zero_cb, zero_cb, top_k=3)
        self.assertNotIn(0, cand_ids[0].tolist())
        self.assertNotIn(1, cand_ids[0].tolist())
        self.assertNotIn(2, cand_ids[0].tolist())
        self.assertEqual(cand_ids[0].tolist(), [3, 4, 5])
        self.assertTrue(np.all(np.isfinite(unary)))

    def _write_safetensors(self, header: bytes | None = None, payload: bytes = b"", hdr_len_override: int | None = None, raw: bytes | None = None) -> Path:
        fd, name = tempfile.mkstemp(suffix=".safetensors")
        import os
        os.close(fd)
        p = Path(name)
        if raw is not None:
            p.write_bytes(raw)
        else:
            hl = hdr_len_override if hdr_len_override is not None else len(header or b"")
            p.write_bytes(struct.pack("<Q", hl) + (header or b"") + payload)
        self.addCleanup(lambda: p.unlink(missing_ok=True))
        return p

    def _make_valid_file(self, meta: dict, payload: bytes = b"\x00\x00\x00\x00") -> Path:
        header = json.dumps(meta).encode("utf-8")
        return self._write_safetensors(header=header, payload=payload)

    def test_safetensors_rejects_short_file(self):
        p = self._write_safetensors(raw=b"\x01\x02\x03\x04\x05")
        with self.assertRaises((ValueError, Exception)):
            _SafetensorsReader(p)

    def test_safetensors_rejects_zero_hdr_len(self):
        p = self._write_safetensors(raw=struct.pack("<Q", 0) + b"{}")
        with self.assertRaises(ValueError):
            _SafetensorsReader(p)

    def test_safetensors_rejects_oversized_hdr_len(self):
        p = self._write_safetensors(raw=struct.pack("<Q", (1 << 20) + 1) + b"x" * 16)
        with self.assertRaises(ValueError):
            _SafetensorsReader(p)

    def test_safetensors_rejects_hdr_len_past_eof(self):
        p = self._write_safetensors(raw=struct.pack("<Q", 100) + b"{}")
        with self.assertRaises(ValueError):
            _SafetensorsReader(p)

    def test_safetensors_array_rejects_bad_offsets(self):
        cases = [
            ({"w": {"dtype": "F32", "shape": [1], "data_offsets": [-1, 4]}}, b"\x00" * 8),
            ({"w": {"dtype": "F32", "shape": [1], "data_offsets": [4, 0]}}, b"\x00" * 8),
            ({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 100]}}, b"\x00" * 4),
            ({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0.0, 4]}}, b"\x00" * 4),
            ({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4.0]}}, b"\x00" * 4),
            ({"w": {"dtype": "F32", "shape": [1], "data_offsets": [True, 4]}}, b"\x00" * 4),
            ({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, False]}}, b"\x00" * 4),
            ({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4.0]}}, b"\x00" * 4),
            ({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}, b"\x00" * 4),  # control valid size? see below
        ]
        # All except the last are invalid; the last is a valid entry for shape [1] F32.
        for i, (meta, payload) in enumerate(cases[:-1]):
            with self.subTest(i=i):
                p = self._make_valid_file(meta, payload=payload)
                r = _SafetensorsReader(p)
                try:
                    with self.assertRaises(ValueError):
                        r.array("w")
                finally:
                    r.close()

    def test_safetensors_array_accepts_valid(self):
        meta = {"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
        p = self._make_valid_file(meta, payload=b"\x00\x00\x00\x00")
        r = _SafetensorsReader(p)
        try:
            arr = r.array("w")
            self.assertEqual(arr.shape, (1,))
            self.assertEqual(arr.dtype, np.dtype("<f4"))
        finally:
            r.close()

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
