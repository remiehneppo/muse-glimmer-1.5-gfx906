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


@unittest.skipUnless(os.environ.get("MUSE_CHECK_GEMV"), "CMake host checker")
class Reduction(unittest.TestCase):
    def test_compare_reductions(self):
        n, k = 6656, 19968
        groups = k // 256
        s_even, s_odd, s_last = 2.0**-8, 2.0**-7, 2.0**-6
        sx = np.float32(0.5)

        # Even groups sum to 0, odd groups sum to -768, last group (77) sums to 512.
        a_even = np.tile(np.array([1, -1], "i1"), 128)
        a_odd = np.full(256, -3, dtype="i1")
        a_last = np.tile(np.array([5, -1], "i1"), 128)
        half_pairs = groups // 2 - 1
        a = np.concatenate(
            [np.tile(np.concatenate([a_even, a_odd]), half_pairs), a_even, a_last]
        )
        sums = group_sums(a[None, :]).astype("<i4")

        low_codes, high_codes = bytes(range(128)), bytes(range(128, 256))
        pair_codes = (
            low_codes * (groups - 1)
            + high_codes
            + high_codes * (groups - 1)
            + low_codes
        )

        # Analytic totals (all values exact dyadic in FP16, BF16, and FP32):
        #   bytes 0..127: sum(q)=1408; bytes 128..255: sum(q)=2432.
        #   [1,-1] gives dot=-64; a_odd=-3 gives -3*sum(q); [5,-1]=2+3*[1,-1] gives 2*sum(q)-192.
        even_meta, odd_meta = (-6.5, -3.25, -7.5), (-5.5, -2.75, -9.5)

        def row_params(offsets):
            o_even, o_odd, o_last = offsets
            return (
                np.array([s_even, o_even, s_odd, o_odd], "<f2").tobytes() * half_pairs
                + np.array([s_even, o_even, s_last, o_last], "<f2").tobytes()
            )

        def row_expected(base_sum, last_sum, offsets):
            o_even, o_odd, o_last = offsets
            even_g = (-64 + 0 * o_even) * s_even
            odd_g = (-3 * base_sum + (-768) * o_odd) * s_odd
            last_g = (2 * last_sum - 192 + 512 * o_last) * s_last
            return np.float32(
                ((half_pairs + 1) * even_g + half_pairs * odd_g + last_g) * sx
            )

        expected_pair = np.array(
            [row_expected(1408, 2432, even_meta), row_expected(2432, 1408, odd_meta)],
            "<f4",
        ).tobytes()
        pair_params = row_params(even_meta) + row_params(odd_meta)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "down.bin"
            with path.open("wb") as f:
                f.write(HEADER.pack(b"MIGEMV01", REVISION.encode(), 906, n, k))
                f.write(a.tobytes() + sums.tobytes() + sx.tobytes())
                for _ in range(n // 2):
                    f.write(pair_codes)
                for _ in range(n // 2):
                    f.write(pair_params)
                # Both meta and grouped references equal the exact dyadic output.
                for _ in range(2):
                    f.write(expected_pair * (n // 2))

            def run():
                return subprocess.run(
                    [os.environ["MUSE_CHECK_GEMV"], "--compare-reductions", str(path)],
                    capture_output=True,
                    text=True,
                    check=False,
                )

            result = run()
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(result.stdout)
            self.assertEqual((data["n"], data["k"]), (n, k))
            self.assertEqual(data["backend"], "cpu")
            self.assertEqual(data["revision"], REVISION)
            self.assertEqual(data["seed"], 906)
            self.assertEqual(data["local_dots_checked"], n * k // 8)
            for field in ("group", "row", "group_meta", "row_meta", "delta"):
                self.assertEqual(data[field + "_rel_l2"], 0)
                self.assertEqual(data[field + "_max_abs"], 0)

            # A corrupt grouped reference must invalidate the comparison.
            with path.open("r+b") as f:
                f.seek(-4, 2)
                f.write(np.float32(0).tobytes())
            bad = run()
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("reduction mismatch", bad.stderr)
            self.assertEqual(bad.stdout, "")
