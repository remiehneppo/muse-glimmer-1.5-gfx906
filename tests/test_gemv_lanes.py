import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.bench_input import HEADER
from tools.checkpoint import REVISION
from tools.quant import group_sums


def _expected(codes, params, a, sums, sx):
    groups = len(sums)
    raw = codes.reshape(groups, 32, 4)
    q = np.stack([raw & 15, raw >> 4], axis=2).reshape(groups, 256).astype("f8")
    ag = a.reshape(groups, 256).astype("f8")
    s, o = params[:, 0].astype("f8"), params[:, 1].astype("f8")
    # Independent meta path: exact BF16 dequant per element, then dot product.
    w = (q + o[:, None]) * s[:, None]
    w32 = w.astype("f4").view("u4")
    assert np.array_equal(w32, (w32 + 0x7FFF + ((w32 >> 16) & 1)) & 0xFFFF0000)
    assert np.sum(np.abs(w * ag)) * 1024 < 2**24
    meta = np.float32(np.sum(w * ag) * float(sx))
    # Independent grouped path: INT32 dot + group_sum * offset, then scale.
    dot = np.sum(q * ag, axis=1)
    grouped = np.float32(np.sum((dot + sums.astype("f8") * o) * s) * float(sx))
    return meta, grouped


@unittest.skipUnless(os.environ.get("MUSE_CHECK_GEMV"), "CMake host checker")
class GemvLanes(unittest.TestCase):
    def test_compare_lanes(self):
        n, k, groups = 6656, 4096, 16
        rng = np.random.default_rng(906)
        a = rng.integers(-4, 5, size=k, dtype="i1")
        sums = group_sums(a[None, :]).astype("<i4").ravel()
        sx = np.float32(0.5)
        codes = rng.integers(0, 256, size=(3, groups, 128), dtype="u1")
        g = np.arange(groups)
        params = np.empty((3, groups, 2), "<f2")
        for r in range(3):
            params[r, :, 0] = 2.0**-8 * (1 << ((g + r) % 3))
            params[r, :, 1] = -0.25 * (4 * ((g + r) % 11) + (g % 3) + 1)
        self.assertTrue(np.all(params[:, :, 1] != np.trunc(params[:, :, 1])))
        self.assertTrue(np.all(sums != 0))
        self.assertEqual(len(set(sums.tolist())), groups)
        exp = [_expected(codes[r], params[r], a, sums, sx) for r in range(3)]
        meta_rows = np.array([e[0] for e in exp], "<f4")
        grp_rows = np.array([e[1] for e in exp], "<f4")
        np.testing.assert_array_equal(meta_rows, grp_rows)
        self.assertEqual(len(set(grp_rows.tolist())), 3)
        pairs = n // 2 - 1
        meta_out = np.concatenate([np.tile(meta_rows[:2], pairs), meta_rows[[0, 2]]])
        grp_out = np.concatenate([np.tile(grp_rows[:2], pairs), grp_rows[[0, 2]]])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "o.bin"
            with path.open("wb") as f:
                f.write(HEADER.pack(b"MIGEMV01", REVISION.encode(), 906, n, k))
                f.write(a.tobytes() + sums.tobytes() + sx.tobytes())
                for _ in range(pairs):
                    f.write(codes[:2].tobytes())
                f.write(codes[0].tobytes() + codes[2].tobytes())
                for _ in range(pairs):
                    f.write(params[:2].tobytes())
                f.write(params[0].tobytes() + params[2].tobytes())
                f.write(meta_out.tobytes() + grp_out.tobytes())

            def run():
                return subprocess.run(
                    [os.environ["MUSE_CHECK_GEMV"], "--compare-lanes", str(path)],
                    capture_output=True,
                    text=True,
                    check=False,
                )

            result = run()
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = [json.loads(line) for line in result.stdout.splitlines()]
            # One ULP at the last output can pass an aggregate L2 check.
            with path.open("r+b") as f:
                f.seek(-4, 2)
                f.write(np.nextafter(grp_out[-1], np.float32(np.inf)).tobytes())
            corrupt = run()
            self.assertNotEqual(corrupt.returncode, 0)
            self.assertEqual(corrupt.stdout, "")
            self.assertIn("layout changed grouped output", corrupt.stderr)
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual((row["n"], row["k"]), (n, k))
            self.assertEqual(row["dots_checked"], n * groups)
            self.assertEqual(row["rel_l2"], 0)
            self.assertEqual(row["meta_rel_l2"], 0)
        want = {(8, 128), (16, 64), (32, 32), (64, 32)}
        self.assertEqual({(r["lanes"], r["load_bits"]) for r in rows}, want)
