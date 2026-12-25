import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar

import numpy as np

from tools.bench_input import HEADER, prepare
from tools.checkpoint import REVISION
from tools.quant import activation, group_sums


class Tile:
    specs: ClassVar = {"tiny.codes": ("U8", (3, 128))}

    def read_section(self, key, first, count):
        if key.endswith(".codes"):
            return np.tile(np.arange(128, dtype="u1"), (count, 1))
        return np.tile(np.array([[[0.125, -7.5]]], "f2"), (count, 1, 1))


class Inputs(unittest.TestCase):
    def test_layout(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tiny.bin"
            prepare(Tile(), "tiny", path, None)
            raw = path.read_bytes()
            self.assertEqual(
                HEADER.unpack_from(raw), (b"MIGEMV01", REVISION.encode(), 906, 3, 256)
            )
            x = np.random.default_rng(906).normal(size=(1, 256)).astype("f4")
            a, sx = activation(x)
            data = raw[HEADER.size :]
            self.assertEqual(data[:256], a.tobytes())
            self.assertEqual(data[256:260], group_sums(a).tobytes())
            self.assertEqual(data[260:264], sx.astype("f4").tobytes())
            self.assertEqual(data[264:648], bytes(range(128)) * 3)
            self.assertEqual(
                data[648:660], Tile().read_section("tiny.meta", 0, 3).tobytes()
            )
            ref = np.frombuffer(data[660:], "<f4").reshape(2, 3)
            np.testing.assert_array_equal(ref[0], ref[1])

    @unittest.skipUnless(os.environ.get("MUSE_CHECK_GEMV"), "CMake host checker")
    def test_cpp_reader(self):
        # O projection, all 256 byte patterns. Each pair of groups covers all 256 values.
        n, k = 6656, 4096
        a = np.full(k, -127, dtype="i1")
        groups = k // 256
        scale = 2.0**-8
        # Mean codes for bytes 0..127 and 128..255 are 5.5 and 9.5.
        # With offset -6.5 and alternating scales, the means become -1 and +6.
        expected = np.float32(-127 * k * 2.5 * scale)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "o.bin"

            def run(*options):
                return subprocess.run(
                    [os.environ["MUSE_CHECK_GEMV"], *options, str(path)],
                    capture_output=True,
                    text=True,
                    check=False,
                )

            with path.open("wb") as f:
                f.write(HEADER.pack(b"MIGEMV01", REVISION.encode(), 906, n, k))
                f.write(a.tobytes())
                f.write(group_sums(a[None, :]).tobytes())
                f.write(np.float32(1).tobytes())
                f.write(bytes(range(256)) * (n * k // 512))
                params_start = f.tell()
                pair = np.array([scale, -6.5, 2 * scale, -6.5], "f2")
                f.write(pair.tobytes() * (groups * n // 2))
                f.write(expected.tobytes() * (2 * n))
            result = run()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(len(result.stdout.splitlines()), 3)
            catalog = run("--catalog")
            self.assertEqual(catalog.returncode, 0, catalog.stderr)
            rows = [json.loads(line) for line in catalog.stdout.splitlines()]
            self.assertEqual(len({row["kernel_id"] for row in rows}), 8)
            for row in rows:
                self.assertEqual(row["op"], "o")
                self.assertFalse(row["fallback"])
                self.assertEqual(row["meta_max_abs"], 0)
            for requested in ("", "obsolete.v0", "gemv.meta.v1"):
                selected = run("--kernel", requested)
                self.assertEqual(selected.returncode, 0, selected.stderr)
                row = json.loads(selected.stdout)
                self.assertEqual(row["kernel_id"], "gemv.meta.v1")
                self.assertEqual(row["fallback"], requested != row["kernel_id"])
                self.assertEqual(row["meta_max_abs"], 0)
            # Cancel each group exactly with nonzero, all-negative A8.
            with path.open("r+b") as f:
                f.seek(params_start)
                pair = np.array([scale, -5.5, 2 * scale, -9.5], "f2")
                f.write(pair.tobytes() * (groups * n // 2))
                f.write(bytes(2 * n * 4))
            zero = run()
            self.assertEqual(zero.returncode, 0, zero.stderr)
            self.assertEqual(zero.stdout.count("meta_rel_l2=0\n"), 3)
            with path.open("r+b") as f:
                f.seek(HEADER.size + k)
                f.write(bytes(4))
            self.assertIn("incorrect A8 sum", run().stderr)
            path.write_bytes(HEADER.pack(b"MIGEMV01", REVISION.encode(), 906, n, k))
            self.assertNotEqual(run().returncode, 0)
            path.write_bytes(HEADER.pack(b"MIGEMV01", REVISION.encode(), 906, n + 1, k))
            self.assertIn("unexpected GEMV shape", run().stderr)
