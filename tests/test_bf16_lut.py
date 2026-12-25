import os
import struct
import unittest
from pathlib import Path

import numpy as np

from tools.reference import load_kernel, projection


def _f32(value):
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _bf16_f32(value):
    bits = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    if (bits & 0x7F800000) == 0x7F800000 and (bits & 0x007FFFFF):
        return struct.unpack("<f", struct.pack("<I", 0x7FC00000))[0]
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _independent_expected(packed, scale, offset, x):
    """Pure-Python 16-entry BF16 LUT reference independent of tools.decode/quant."""
    m, k = x.shape
    n = packed.shape[0]
    groups = k // 256
    weights = np.empty((n, k), dtype=np.float64)
    scales_x = []
    codes_x = []
    for t in range(m):
        amax = float(np.max(np.abs(x[t])))
        sx = np.float16(max(_f32(amax / 127.0), 2.0**-24))
        scales_x.append(float(sx))
        row_q = np.clip(np.rint(x[t].astype(np.float32) / sx), -127, 127)
        codes_x.append(row_q.astype(np.float32))
    for r in range(n):
        for g in range(groups):
            s = _f32(scale[r, g])
            o = _f32(offset[r, g])
            lut = [_bf16_f32(_f32(_f32(q + o) * s)) for q in range(16)]
            base = g * 256
            w = np.empty(256, dtype=np.float32)
            for i in range(128):
                b = int(packed[r, g * 128 + i])
                w[2 * i] = lut[b & 0x0F]
                w[2 * i + 1] = lut[b >> 4]
            weights[r, base : base + 256] = w
    a = np.asarray(codes_x, dtype="f8") * np.asarray(scales_x)[:, None]
    return a @ weights.T, np.abs(a) @ np.abs(weights).T


def _check_reduction(actual, args):
    expected, magnitude = _independent_expected(*args)
    # Near exact cancellation, relative error against the final sum is undefined.
    # Bound FP32 reductions against FP64 by gamma_(K+2) times the absolute dot.
    nu = (args[3].shape[1] + 2) * 2.0**-24
    np.testing.assert_array_less(
        np.abs(actual - expected), np.nextafter(magnitude * nu / (1 - nu), np.inf)
    )


def _assert_bitwise_equal(actual, expected):
    if actual.dtype != np.float32 or expected.dtype != np.float32:
        raise AssertionError(
            f"expected float32, got {actual.dtype} and {expected.dtype}"
        )
    if actual.shape != expected.shape:
        raise AssertionError(f"shape mismatch: {actual.shape} != {expected.shape}")
    np.testing.assert_array_equal(
        np.ascontiguousarray(actual).view(np.uint32),
        np.ascontiguousarray(expected).view(np.uint32),
    )


def _adversarial_case():
    """Adversarial groups covering all 16 codes, RTNE ties, subnormals, zeros, extremes."""
    n, k = 10, 512
    i = np.arange(128, dtype=np.uint8)
    # Every nibble value 0..15 appears 8 times in both even (low) and odd (high) slots.
    base_bytes = (i % 16) | (((i // 8) % 16) << 4)
    packed = np.empty((n, k // 2), dtype=np.uint8)
    for r in range(n):
        packed[r, :128] = np.roll(base_bytes, r)
        packed[r, 128:] = np.roll(base_bytes ^ np.uint8(0xFF), r * 3)

    # One regime per row so large scales do not mask ties, subnormals, or signed zeros.
    meta = [
        # (s0, o0, s1, o1)
        (0.1, -7.5, -0.075, -6.25),  # fractional non-pow2; grouped differs
        (1.0, 2.0**-8, 1.0, 3.0 * 2.0**-8),  # +RTNE tie even-LSB / odd-LSB
        (-1.0, 2.0**-8, -1.0, 3.0 * 2.0**-8),  # -RTNE tie even-LSB / odd-LSB
        (1.0, 1.0 + 3.0 * 2.0**-8, 2.0, 2.0**-7),  # higher-mantissa RTNE ties
        (2.0**-24, -7.5, 2.0**-24, 7.5),  # min positive subnormal FP16 scale
        (-(2.0**-24), -0.5, -(2.0**-24), 0.5),  # min negative subnormal FP16 scale
        (-0.0, 0.0, -0.0, 0.0),  # negative zero scale throughout row
        (0.0, 0.0, 0.0, 0.0),  # positive zero scale throughout row
        (65504.0, -7.5, -65504.0, 7.5),  # max finite FP16 scale, cancelling
        (0.25, -4.0, -0.25, -4.0),  # exact cancellation across groups
    ]
    scale = np.array([[s0, s1] for s0, _, s1, _ in meta], dtype=np.float16)
    offset = np.array([[o0, o1] for _, o0, _, o1 in meta], dtype=np.float16)
    packed[9, 128:] = packed[9, :128]  # force exact group cancellation on row 9

    rng = np.random.default_rng(1608)
    x = rng.normal(size=(6, k)).astype(np.float32)
    x[0] = 0.0
    x[1] = np.tile(np.array([127.0, -127.0], dtype=np.float32), k // 2)
    x[2] = np.tile(np.array([1.0, -1.0, 0.0, 0.5], dtype=np.float32), k // 4)
    return packed, scale, offset, x


def _single_code_case():
    """Single active element per row so independent scalar LUT matches bitwise."""
    k = 256
    i = np.arange(128, dtype=np.uint8)
    codes_low = i % 16
    codes_high = (i + 5) % 16
    row_bytes = codes_low | (codes_high << 4)
    packed = np.tile(row_bytes, (5, 1))
    scale = np.array([[0.1], [1.0], [-1.0], [2.0**-24], [-0.0]], dtype=np.float16)
    offset = np.array(
        [[-7.5], [3.0 * 2.0**-8], [2.0**-8], [-0.5], [0.0]], dtype=np.float16
    )
    # Place one 127.0 at each code 0..15 for both even (cols 0..30) and odd (first match).
    x = np.zeros((32, k), dtype=np.float32)
    for q in range(16):
        x[q, 2 * q] = 127.0
        odd_idx = int(np.nonzero(codes_high == q)[0][0])
        x[16 + q, 2 * odd_idx + 1] = 127.0
    return packed, scale, offset, x


class TestBf16Lut(unittest.TestCase):
    def test_numpy_bitwise_parity_and_grouped_differs(self):
        packed, scale, offset, x = _adversarial_case()
        lut = projection(packed, scale, offset, x, "bf16_lut")
        meta = projection(packed, scale, offset, x, "meta")
        grouped = projection(packed, scale, offset, x, "grouped")

        _assert_bitwise_equal(lut, meta)
        self.assertGreater(float(np.max(np.abs(lut[:, 0] - grouped[:, 0]))), 0.0)
        self.assertFalse(np.array_equal(lut.view(np.uint32), grouped.view(np.uint32)))

    def test_independent_expected_exact_and_adversarial(self):
        packed, scale, offset, x = _single_code_case()
        lut = projection(packed, scale, offset, x, "bf16_lut")
        expected = _independent_expected(packed, scale, offset, x)[0].astype("f4")
        _assert_bitwise_equal(lut, expected)

        # Also verify adversarial multi-group values match independent reference closely.
        ap, asc, aoff, ax = _adversarial_case()
        alut = projection(ap, asc, aoff, ax, "bf16_lut")
        _check_reduction(alut, (ap, asc, aoff, ax))

    def test_multi_shape_numpy_parity(self):
        rng = np.random.default_rng(42)
        for k in (256, 768, 4096):
            packed = rng.integers(256, size=(5, k // 2), dtype=np.uint8)
            scale = rng.uniform(1e-4, 0.2, size=(5, k // 256)).astype(np.float16)
            offset = rng.uniform(-12.0, -4.0, size=scale.shape).astype(np.float16)
            x = rng.normal(size=(3, k)).astype(np.float32)
            x[0] = 0.0
            _assert_bitwise_equal(
                projection(packed, scale, offset, x, "bf16_lut"),
                projection(packed, scale, offset, x, "meta"),
            )

    @unittest.skipUnless(os.environ.get("MUSE_REFERENCE_LIB"), "optional OpenMP helper")
    def test_cpp_bitwise_parity_and_grouped_differs(self):
        kernel = load_kernel(Path(os.environ["MUSE_REFERENCE_LIB"]))
        packed, scale, offset, x = _adversarial_case()
        lut = projection(packed, scale, offset, x, "bf16_lut", kernel)
        meta = projection(packed, scale, offset, x, "meta", kernel)
        grouped = projection(packed, scale, offset, x, "grouped", kernel)

        _assert_bitwise_equal(lut, meta)
        self.assertGreater(float(np.max(np.abs(lut[:, 0] - grouped[:, 0]))), 0.0)

        sp, ssc, soff, sx = _single_code_case()
        _assert_bitwise_equal(
            projection(sp, ssc, soff, sx, "bf16_lut", kernel),
            _independent_expected(sp, ssc, soff, sx)[0].astype("f4"),
        )
        _check_reduction(lut, (packed, scale, offset, x))

    def test_benchmark_detects_lut_errors(self):
        from unittest.mock import patch

        from tools.bench_projection import bench_case

        packed, scale, offset, x = _single_code_case()
        weights = packed, scale, offset
        result = bench_case(weights, x, None, 1, 3)
        self.assertTrue(result["lut_vs_meta"]["exact_bytes"])
        self.assertGreater(result["grouped_vs_meta"]["bit_mismatches"], 0)
        for sample in result["timings_ms"].values():
            self.assertLessEqual(sample["p50"], sample["p95"])

        def corrupt(*args):
            result = projection(*args)
            if args[4] == "bf16_lut":
                result.view("u4")[0, 0] ^= np.uint32(1)
            return result

        with patch("tools.bench_projection.projection", side_effect=corrupt):
            result = bench_case(weights, x, None, 1, 1)
        self.assertFalse(result["lut_vs_meta"]["exact_bytes"])
