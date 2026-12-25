import os
import struct
import subprocess
import unittest

import numpy as np

from tools.bench_swiglu import encode, run, synthetic
from tools.reference import sigmoid

WIDTH = 19968
GROUP = 256
PAIRS_BYTES = WIDTH * 2 * 4
TOTAL_BYTES = WIDTH * 3 * 4


def _unpack(raw):
    pairs = np.frombuffer(raw[:PAIRS_BYTES], dtype="<f4").reshape(WIDTH, 2)
    z = np.frombuffer(raw[PAIRS_BYTES:], dtype="<f4")
    return pairs, z


class SwiGLUTest(unittest.TestCase):
    def test_zeros(self):
        pairs = np.zeros((WIDTH, 2), dtype=np.float32)
        raw = encode(pairs)
        self.assertIsInstance(raw, bytes)
        self.assertEqual(len(raw), TOTAL_BYTES)
        self.assertEqual(raw, bytes(TOTAL_BYTES))

    def test_payload_ordering(self):
        rng = np.random.default_rng(906)
        gate = rng.uniform(-4.0, 4.0, size=WIDTH).astype(np.float32)
        up = rng.uniform(-4.0, 4.0, size=WIDTH).astype(np.float32)
        gate[0], up[0] = np.float32(1.25), np.float32(-3.5)
        gate[1], up[1] = np.float32(-0.75), np.float32(2.25)
        gate[-1], up[-1] = np.float32(3.125), np.float32(-1.625)
        pairs = np.asfortranarray(np.column_stack((gate, up)).astype(np.float32))

        raw = encode(pairs)
        self.assertIsInstance(raw, bytes)
        self.assertEqual(len(raw), TOTAL_BYTES)
        self.assertEqual(
            struct.unpack_from("<4f", raw, 0),
            (1.25, -3.5, -0.75, 2.25),
        )
        self.assertEqual(
            struct.unpack_from("<2f", raw, PAIRS_BYTES - 8),
            (3.125, -1.625),
        )

        expected_z = gate * sigmoid(gate) * up
        self.assertEqual(raw[:PAIRS_BYTES], pairs.astype("<f4", order="C").tobytes())
        self.assertEqual(raw[PAIRS_BYTES:], expected_z.astype("<f4").tobytes())

        got_pairs, got_z = _unpack(raw)
        np.testing.assert_array_equal(got_pairs, pairs)
        np.testing.assert_array_equal(got_z, expected_z)

    def test_last_group_peak(self):
        pairs = np.zeros((WIDTH, 2), dtype=np.float32)
        pairs[: WIDTH - GROUP, 0] = np.float32(0.01)
        pairs[: WIDTH - GROUP, 1] = np.float32(-0.01)
        pairs[WIDTH - GROUP :, 0] = np.float32(0.5)
        pairs[WIDTH - GROUP :, 1] = np.float32(0.25)
        pairs[-1] = (np.float32(12.0), np.float32(-64.0))

        raw = encode(pairs)
        self.assertEqual(len(raw), TOTAL_BYTES)
        got_pairs, got_z = _unpack(raw)
        expected_z = pairs[:, 0] * sigmoid(pairs[:, 0]) * pairs[:, 1]

        np.testing.assert_array_equal(got_pairs, pairs)
        np.testing.assert_array_equal(got_z, expected_z)
        self.assertEqual(int(np.argmax(np.abs(got_z))), WIDTH - 1)
        self.assertGreater(
            float(np.max(np.abs(got_z[WIDTH - GROUP :]))),
            float(np.max(np.abs(got_z[: WIDTH - GROUP]))),
        )

    def test_extreme_negative_gate(self):
        pairs = np.zeros((WIDTH, 2), dtype=np.float32)
        extremes = np.array(
            [-80.0, -88.0, -100.0, -1000.0, -1e20, -np.finfo(np.float32).max],
            dtype=np.float32,
        )
        pairs[: len(extremes), 0] = extremes
        pairs[: len(extremes), 1] = np.float32(1.0)
        pairs[-2] = (np.float32(-np.finfo(np.float32).max), np.float32(1e20))
        pairs[-1] = (np.float32(-np.finfo(np.float32).max), np.float32(-1e20))

        raw = encode(pairs)
        self.assertEqual(len(raw), TOTAL_BYTES)
        got_pairs, got_z = _unpack(raw)
        expected_z = pairs[:, 0] * sigmoid(pairs[:, 0]) * pairs[:, 1]

        self.assertTrue(np.isfinite(got_z).all())
        np.testing.assert_array_equal(got_pairs, pairs)
        np.testing.assert_array_equal(got_z, expected_z)
        np.testing.assert_array_equal(got_z[3:6], np.zeros(3, dtype=np.float32))
        np.testing.assert_array_equal(got_z[-2:], np.zeros(2, dtype=np.float32))

    def test_invalid_shape(self):
        shapes = (
            (WIDTH * 2,),
            (1, WIDTH, 2),
            (WIDTH - 1, 2),
            (WIDTH + 1, 2),
            (WIDTH, 1),
            (WIDTH, 3),
            (2, WIDTH),
        )
        for shape in shapes:
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                encode(np.zeros(shape, dtype=np.float32))

    def test_invalid_dtype(self):
        for dtype in (np.float64, np.float16, np.int32, np.uint8, np.bool_):
            with self.subTest(dtype=dtype), self.assertRaises(ValueError):
                encode(np.zeros((WIDTH, 2), dtype=dtype))

    def test_nonfinite_input(self):
        for col in (0, 1):
            for bad in (np.nan, np.inf, -np.inf):
                with self.subTest(col=col, bad=bad):
                    pairs = np.zeros((WIDTH, 2), dtype=np.float32)
                    pairs[-1, col] = np.float32(bad)
                    with self.assertRaises(ValueError):
                        encode(pairs)

    def test_nonfinite_output(self):
        cases = (
            (np.float32(1e20), np.float32(1e20)),
            (np.float32(1e20), np.float32(-1e20)),
            (np.float32(np.finfo(np.float32).max), np.float32(2.0)),
        )
        for gate_val, up_val in cases:
            with self.subTest(gate=gate_val, up=up_val):
                pairs = np.zeros((WIDTH, 2), dtype=np.float32)
                pairs[-1] = (gate_val, up_val)
                with self.assertRaises(ValueError):
                    encode(pairs)


@unittest.skipUnless(os.environ.get("MUSE_CHECK_SWIGLU"), "requires C++ checker")
class SwiGLUChecker(unittest.TestCase):
    def test_global_peak_and_quantization(self):
        rows = run(os.environ["MUSE_CHECK_SWIGLU"], synthetic())
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertTrue(row["split_exact"])
            self.assertEqual(row["tiles"], 78)
            for key in ("scale_changed", "codes_changed", "sums_changed"):
                self.assertEqual(row[key], 0)
        self.assertEqual(rows[0]["sx"], 2**-24)
        self.assertEqual(rows[1]["sx"], 1)
        self.assertEqual(rows[2]["sx"], 2**-24)

    def test_missing_or_corrupt_a8_reference(self):
        data = encode(np.zeros((WIDTH, 2), "f4"))
        for tail in (b"", bytes(4 + WIDTH + 78 * 4)):
            proc = subprocess.run(
                [os.environ["MUSE_CHECK_SWIGLU"]],
                input=data + tail,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertEqual(proc.stdout, b"")
