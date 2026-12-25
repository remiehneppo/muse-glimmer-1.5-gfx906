import struct
import unittest

import numpy as np

from tools.decode import (
    GROUP_SIZE,
    bf16_bits_to_fp32,
    compare_cast_error,
    decode_bf16,
    decode_fp32,
    fp32_to_bf16_bits,
    unpack_codes,
)


def _scalar_fp32_to_bf16_bits(value):
    """Independent scalar IEEE-754 RTNE oracle using Python struct (no NumPy bit math)."""
    (bits,) = struct.unpack("<I", struct.pack("<f", value))
    if (bits & 0x7F800000) == 0x7F800000 and (bits & 0x007FFFFF) != 0:
        return 0x7FC0
    sign = (bits >> 16) & 0x8000
    low = bits & 0xFFFF
    hi = bits >> 16
    if (bits & 0x7F800000) == 0x7F800000:
        return hi
    if low > 0x8000 or (low == 0x8000 and (hi & 1) == 1):
        hi += 1
    return (hi & 0xFFFF) if (sign == 0 or hi <= 0xFFFF) else 0xFF80


def _scalar_decode_bf16_oracle(packed, scale, offset):
    """Independent scalar Meta-style decode: group-256 FP32 math, then RTNE cast to BF16."""
    rows, half_k = packed.shape
    k = half_k * 2
    out = np.empty((rows, k), dtype=np.uint16)
    for r in range(rows):
        for c in range(k):
            byte = int(packed[r, c // 2])
            q = (byte & 0xF) if (c % 2 == 0) else (byte >> 4)
            g = c // GROUP_SIZE
            s = struct.unpack("<f", struct.pack("<f", float(scale[r, g])))[0]
            o = struct.unpack("<f", struct.pack("<f", float(offset[r, g])))[0]
            sum_f32 = struct.unpack("<f", struct.pack("<f", float(q) + o))[0]
            val_f32 = struct.unpack("<f", struct.pack("<f", sum_f32 * s))[0]
            out[r, c] = _scalar_fp32_to_bf16_bits(val_f32)
    return out


class DecodeQ4(unittest.TestCase):
    def test_unpack_all_256_bytes(self):
        all_bytes = np.arange(256, dtype=np.uint8).reshape(2, 128)
        codes = unpack_codes(all_bytes)
        self.assertEqual(codes.shape, (2, 256))
        self.assertEqual(codes.dtype, np.uint8)
        expected_even = all_bytes & 0x0F
        expected_odd = all_bytes >> 4
        np.testing.assert_array_equal(codes[:, 0::2], expected_even)
        np.testing.assert_array_equal(codes[:, 1::2], expected_odd)

    def test_fp32_to_bf16_bits_edge_cases(self):
        raw_cases = [
            0x00000000,  # +0.0
            0x80000000,  # -0.0
            0x7F800000,  # +inf
            0xFF800000,  # -inf
            0x7FC00000,  # canonical +qNaN
            0xFFC00000,  # -qNaN
            0x7F800001,  # +sNaN
            0x7FFFFFFF,  # +NaN max payload
            0x3F800000,  # 1.0 exact
            0x3F807FFF,  # just below tie -> even down
            0x3F808000,  # exact tie, even LSB -> down
            0x3F808001,  # just above tie -> up
            0x3F818000,  # exact tie, odd LSB -> up
            0xBF808000,  # negative exact tie, even LSB -> toward zero
            0xBF818000,  # negative exact tie, odd LSB -> away from zero
            0x3F7F8000,  # mantissa carry into exponent (0.99609375 -> 1.0)
            0xBF7F8000,  # negative mantissa carry (-0.99609375 -> -1.0)
            0x7F7FFFFF,  # max finite FP32 -> +inf overflow
            0xFF7FFFFF,  # min finite FP32 -> -inf overflow
            0x00000001,  # smallest FP32 subnormal -> 0
            0x00008000,  # tie between 0 and smallest BF16 subnormal (even -> 0)
            0x00008001,  # just above tie -> smallest BF16 subnormal (0x0001)
            0x00018000,  # tie with odd LSB -> 0x0002
            0x007F8000,  # subnormal carrying into normal BF16 (0x0080)
        ]
        f32 = np.array(raw_cases, dtype=np.uint32).view(np.float32)
        got = fp32_to_bf16_bits(f32)
        expected = np.array(
            [_scalar_fp32_to_bf16_bits(v) for v in f32], dtype=np.uint16
        )
        np.testing.assert_array_equal(got, expected)
        # Explicit spot checks for critical rounding branches.
        by_raw = dict(zip(raw_cases, got.tolist(), strict=True))
        self.assertEqual(by_raw[0x3F808000], 0x3F80)
        self.assertEqual(by_raw[0x3F818000], 0x3F82)
        self.assertEqual(by_raw[0xBF808000], 0xBF80)
        self.assertEqual(by_raw[0xBF818000], 0xBF82)
        self.assertEqual(by_raw[0x3F7F8000], 0x3F80)
        self.assertEqual(by_raw[0x7F7FFFFF], 0x7F80)
        self.assertEqual(by_raw[0xFF7FFFFF], 0xFF80)
        self.assertEqual(by_raw[0x00008000], 0x0000)
        self.assertEqual(by_raw[0x00008001], 0x0001)
        self.assertEqual(by_raw[0x00018000], 0x0002)
        self.assertEqual(by_raw[0x007F8000], 0x0080)
        self.assertEqual(by_raw[0x7F800001], 0x7FC0)
        self.assertEqual(by_raw[0xFFC00000], 0x7FC0)

        # Exact round-trip widening for finite exact BF16 values.
        exact = np.array(
            [0x0000, 0x8000, 0x3F80, 0xBF80, 0x4000, 0x0001, 0x7F7F], dtype=np.uint16
        )
        np.testing.assert_array_equal(
            fp32_to_bf16_bits(bf16_bits_to_fp32(exact)), exact
        )

    def test_codes_0_to_15_fractional_offsets_and_ties(self):
        # Pack codes 0..15 repeatedly across one 256-element group per row.
        q_row = np.tile(np.arange(16, dtype=np.uint8), 16)
        packed_row = q_row[0::2] | (q_row[1::2] << 4)
        offsets = np.array(
            [
                [-7.5],  # exact half-integer offset
                [-7.25],  # quarter-integer offset
                [-1.0 / 3.0],  # repeating binary fraction rounded to FP16
                [1.0 + 2**-8],  # exact BF16 even tie when q=0, scale=+-1
                [1.0 + 3 * 2**-8],  # exact BF16 odd tie when q=0, scale=+-1
                [0.0],  # tests signed zero with negative scale
            ],
            dtype=np.float16,
        )
        scales = np.array(
            [
                [0.03125],
                [0.1],
                [0.3],
                [1.0],
                [-1.0],
                [-1.0],
            ],
            dtype=np.float16,
        )
        packed = np.tile(packed_row, (len(offsets), 1))
        got = decode_bf16(packed, scales, offsets)
        expected = _scalar_decode_bf16_oracle(packed, scales, offsets)
        np.testing.assert_array_equal(got, expected)
        # Signed zero preserved for q=0, offset=0, scale=-1.0.
        self.assertEqual(int(got[5, 0]), 0x8000)
        # Even tie (q=0, offset=1+2^-8, scale=1) -> 0x3F80.
        self.assertEqual(int(got[3, 0]), 0x3F80)
        # Odd tie (q=0, offset=1+3*2^-8, scale=-1) -> 0xBF82.
        self.assertEqual(int(got[4, 0]), 0xBF82)

    def test_tiny_and_subnormal_scales(self):
        q = np.tile(np.arange(16, dtype=np.uint8), (3, 16))
        packed = q[:, 0::2] | (q[:, 1::2] << 4)
        fp16_min_subnormal = np.float16(2**-24)
        fp16_min_normal = np.float16(2**-14)
        scales = np.array(
            [
                [fp16_min_subnormal],
                [np.float16(3 * 2**-24)],
                [fp16_min_normal],
            ],
            dtype=np.float16,
        )
        offsets = np.array([[-7.5], [-0.125], [1.0 + 2**-8]], dtype=np.float16)
        got = decode_bf16(packed, scales, offsets)
        expected = _scalar_decode_bf16_oracle(packed, scales, offsets)
        np.testing.assert_array_equal(got, expected)
        # Ensure non-zero outputs didn't prematurely flush to zero.
        self.assertTrue(np.any(got[0] != 0))
        self.assertTrue(np.all(np.isfinite(bf16_bits_to_fp32(got))))

    def test_two_group_boundary(self):
        rng = np.random.default_rng(906)
        q = rng.integers(0, 16, size=(4, 512), dtype=np.uint8)
        # Set distinct codes right at the boundary (col 255 vs col 256).
        q[:, 255] = 15
        q[:, 256] = 0
        packed = q[:, 0::2] | (q[:, 1::2] << 4)
        scale = np.array(
            [
                [0.01, 0.5],
                [2**-24, 1.0],
                [-0.25, 0.125],
                [0.03, -0.07],
            ],
            dtype=np.float16,
        )
        offset = np.array(
            [
                [-7.5, -0.25],
                [-1.0, 1.0 + 3 * 2**-8],
                [-8.0, 2.5],
                [0.1, -3.75],
            ],
            dtype=np.float16,
        )
        fp32 = decode_fp32(packed, scale, offset)
        got = decode_bf16(packed, scale, offset)
        expected = _scalar_decode_bf16_oracle(packed, scale, offset)
        np.testing.assert_array_equal(got, expected)
        # Verify col 255 strictly uses group 0 and col 256 strictly uses group 1.
        for r in range(4):
            e255 = np.float32(np.float32(15.0) + np.float32(offset[r, 0])) * np.float32(
                scale[r, 0]
            )
            e256 = np.float32(np.float32(0.0) + np.float32(offset[r, 1])) * np.float32(
                scale[r, 1]
            )
            self.assertEqual(fp32[r, 255], e255)
            self.assertEqual(fp32[r, 256], e256)
            self.assertNotEqual(int(got[r, 255]), int(got[r, 256]))

    def test_separates_pre_cast_and_cast_error(self):
        # Case 1: exact in FP32, rounded by BF16 cast (offset = 1 + 2^-8, q = 0, scale = 1).
        q1 = np.zeros((1, 256), dtype=np.uint8)
        p1 = q1[:, 0::2] | (q1[:, 1::2] << 4)
        s1 = np.array([[1.0]], dtype=np.float16)
        o1 = np.array([[1.0 + 2**-8]], dtype=np.float16)
        exp1 = _scalar_decode_bf16_oracle(p1, s1, o1)
        r1 = compare_cast_error(p1, s1, o1, expected_bf16_bits=exp1)
        self.assertEqual(r1["pre_cast_max_abs"], 0.0)
        self.assertEqual(r1["pre_cast_rel_l2"], 0.0)
        self.assertAlmostEqual(r1["cast_max_abs"], 2**-8, places=12)
        self.assertAlmostEqual(r1["total_max_abs"], 2**-8, places=12)
        self.assertEqual(r1["nonzero_low16_frac"], 1.0)
        self.assertEqual(r1["bit_mismatches"], 0)
        self.assertTrue(r1["exact_bits"])

        # Case 2: non-zero pre-cast error (FP32 loses 2^-24 when added to 8.0), zero BF16 cast error.
        q2 = np.full((1, 256), 8, dtype=np.uint8)
        p2 = q2[:, 0::2] | (q2[:, 1::2] << 4)
        s2 = np.array([[1.0]], dtype=np.float16)
        o2 = np.array([[2**-24]], dtype=np.float16)
        exp2 = _scalar_decode_bf16_oracle(p2, s2, o2)
        r2 = compare_cast_error(p2, s2, o2, expected_bf16_bits=exp2)
        self.assertGreater(r2["pre_cast_max_abs"], 0.0)
        self.assertEqual(r2["cast_max_abs"], 0.0)
        self.assertEqual(r2["total_max_abs"], r2["pre_cast_max_abs"])
        self.assertEqual(r2["nonzero_low16_frac"], 0.0)
        self.assertTrue(r2["exact_bits"])

        # Flipping one reference bit is detected.
        bad = exp1.copy()
        bad[0, 123] ^= np.uint16(1)
        r_bad = compare_cast_error(p1, s1, o1, expected_bf16_bits=bad)
        self.assertEqual(r_bad["bit_mismatches"], 1)
        self.assertFalse(r_bad["exact_bits"])

    def test_validation_rejects_bad_inputs(self):
        packed = np.zeros((2, 256), dtype=np.uint8)
        scale = np.ones((2, 2), dtype=np.float16)
        offset = np.zeros((2, 2), dtype=np.float16)
        # Empty K and non-multiple-of-256 K.
        with self.assertRaises(ValueError):
            decode_bf16(
                np.zeros((2, 0), dtype=np.uint8),
                np.zeros((2, 0), dtype=np.float16),
                np.zeros((2, 0), dtype=np.float16),
            )
        with self.assertRaises(ValueError):
            unpack_codes(packed[:, :-1])
        # Wrong dtype or shape.
        with self.assertRaises(ValueError):
            decode_fp32(packed.astype(np.int8), scale, offset)
        with self.assertRaises(ValueError):
            decode_fp32(packed, scale.astype(np.float32), offset)
        with self.assertRaises(ValueError):
            decode_fp32(packed, scale[:, :1], offset)
        # Non-finite metadata.
        bad_scale = scale.copy()
        bad_scale[0, 1] = np.float16(np.nan)
        with self.assertRaises(ValueError):
            decode_bf16(packed, bad_scale, offset)
        bad_offset = offset.copy()
        bad_offset[1, 0] = np.float16(np.inf)
        with self.assertRaises(ValueError):
            decode_bf16(packed, scale, bad_offset)
        # Wrong dtype for BF16 cast / widen helpers.
        with self.assertRaises(ValueError):
            fp32_to_bf16_bits(np.ones(4, dtype=np.float64))
        with self.assertRaises(ValueError):
            bf16_bits_to_fp32(np.ones(4, dtype=np.int16))

    def test_empty_rows_supported(self):
        packed = np.zeros((0, 128), dtype=np.uint8)
        scale = np.zeros((0, 1), dtype=np.float16)
        offset = np.zeros((0, 1), dtype=np.float16)
        self.assertEqual(decode_bf16(packed, scale, offset).shape, (0, 256))
        report = compare_cast_error(
            packed, scale, offset, expected_bf16_bits=np.zeros((0, 256), np.uint16)
        )
        self.assertTrue(report["exact_bits"])
        self.assertEqual(report["pre_cast_max_abs"], 0.0)
        self.assertEqual(report["cast_max_abs"], 0.0)
