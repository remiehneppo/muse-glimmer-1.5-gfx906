import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.reference import (
    MODES,
    attention,
    fixture,
    load_kernel,
    projection,
    rms,
    rope,
    sigmoid,
)
from tools.trace import compare


class Reference(unittest.TestCase):
    def test_cache_precision(self):
        from tools.reference import cache_values

        x = np.array([1.001, -1.002] * 16, dtype="f4")
        expected = x.astype("f2").astype("f4")
        for local in (True, False):
            np.testing.assert_array_equal(cache_values(x, local, "fp16"), expected)
        np.testing.assert_array_equal(cache_values(x, True, "q4"), expected)
        self.assertFalse(np.array_equal(cache_values(x, True, "meta"), expected))

    def test_norm_and_gate(self):
        x = np.array([[3, 4], [0, 0]], "f4")
        w = np.array([0.5, -1], "f4")
        for eps in [1e-5, 1e-8]:
            ref = x / np.sqrt(12.5 + eps)
            np.testing.assert_allclose(rms(x, eps, w), ref * w, rtol=1e-6)
            np.testing.assert_allclose(rms(x, eps, w, True), ref * (1 + w), rtol=1e-6)
        np.testing.assert_allclose(sigmoid(np.array([-1e4, 0, 1e4], "f4")), [0, 0.5, 1])

    def test_rope_half_split(self):
        x = np.ones((2, 1, 4), "f4")
        result = rope(x, 500000.0)
        np.testing.assert_array_equal(result[0], x[0])
        angles = np.array([1.0, 1 / np.sqrt(500000.0)])
        c, s = np.cos(angles), np.sin(angles)
        np.testing.assert_allclose(result[1, 0], np.r_[c - s, c + s], rtol=1e-6)

    def test_causal_gqa(self):
        rng = np.random.default_rng(906)
        q = rng.normal(size=(5, 4, 8)).astype("f4")
        k, v = rng.normal(size=(2, 5, 2, 8)).astype("f4")
        for window in (None, 2):
            actual = attention(q, k, v, window).reshape(q.shape)
            for i in range(5):
                seq = slice(max(0, i + 1 - (window or 5)), i + 1)
                for h in range(4):
                    prob = np.exp(k[seq, h // 2] @ q[i, h] / np.sqrt(8))
                    ref = prob @ v[seq, h // 2] / prob.sum()
                    np.testing.assert_allclose(actual[i, h], ref, atol=1e-6)

    @unittest.skipUnless(os.environ.get("MUSE_REFERENCE_LIB"), "optional OpenMP helper")
    def test_native_against_numpy(self):
        kernel = load_kernel(Path(os.environ["MUSE_REFERENCE_LIB"]))
        rng = np.random.default_rng(906)
        for k in (256, 4096, 6656, 19968):
            packed = rng.integers(256, size=(7, k // 2), dtype="u1")
            scale = rng.uniform(0.0001, 0.1, size=(7, k // 256)).astype("f2")
            offset = rng.uniform(-12, -4, size=scale.shape).astype("f2")
            x = rng.normal(size=(5, k)).astype("f4")
            x[0] = 0
            for mode in MODES:
                args = packed, scale, offset, x, mode
                result = projection(*args, kernel)
                expected = projection(*args)
                if mode == "grouped":
                    np.testing.assert_array_equal(result, expected)
                else:
                    self.assertLess(
                        np.linalg.norm(result - expected) / np.linalg.norm(expected),
                        1e-5,
                    )

    def test_fixture_and_score(self):
        with tempfile.TemporaryDirectory() as root:
            folders = [Path(root) / "a", Path(root) / "b"]
            for i, folder in enumerate(folders):
                folder.mkdir()
                ids = np.array([200000, 1, 202047])
                logits = np.ones((3, 202048), "f4")
                logits[-1, 1 if i == 0 else 2] = 3
                fixture(
                    folder,
                    ids,
                    "grouped",
                    {"final_norm": np.ones((3, 8), "f4")},
                    logits,
                )
            with self.assertRaisesRegex(
                ValueError, "byte mismatch for head-0.npz:logits"
            ):
                compare(*folders, require_exact=True)
            report = compare(*folders)
            self.assertEqual(report["targets"], 2)
            self.assertEqual(report["logits"]["last_top1"], [1, 2])
            self.assertEqual(report["top1"], 1)
