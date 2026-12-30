import math
import struct
import unittest

import numpy as np

from tools.kv import BYTES_PER_GROUP, GROUP_SIZE, MIN_SCALE, dequantize, quantize


def _f32(value):
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _scalar_quantize_dequantize_oracle(x):
    """Independent scalar oracle following qat_quantization_spec.json kv_cache formula."""
    arr = np.asarray(x, dtype=np.float32)
    leading = arr.shape[:-1]
    dim = arr.shape[-1]
    groups = dim // GROUP_SIZE
    flat = arr.reshape(-1, groups, GROUP_SIZE)
    rows = flat.shape[0]

    packed = np.empty((rows, dim // 2), dtype=np.uint8)
    scale = np.empty((rows, groups), dtype=np.float16)
    offset = np.empty((rows, groups), dtype=np.float16)
    deq = np.empty((rows, dim), dtype=np.float32)

    for r in range(rows):
        for g in range(groups):
            vals = [_f32(flat[r, g, i]) for i in range(GROUP_SIZE)]
            low = min(vals)
            high = max(vals)
            diff = _f32(high - low)
            span = diff if diff > 0.0 else abs(high)
            s_fp16 = np.float16(max(_f32(span / 15.0), _f32(2.0**-24)))
            s_f32 = _f32(s_fp16)
            o_fp16 = np.float16(_f32(low / s_f32))
            o_f32 = _f32(o_fp16)
            scale[r, g] = s_fp16
            offset[r, g] = o_fp16

            qs = []
            for i, v in enumerate(vals):
                scaled = _f32(_f32(v / s_f32) - o_f32)
                # Python round() uses IEEE-754 round-half-to-even (RTNE).
                q = round(scaled)
                q = 0 if q < 0 else (min(q, 15))
                qs.append(q)
                deq[r, g * GROUP_SIZE + i] = _f32(_f32(_f32(q) + o_f32) * s_f32)

            for i in range(0, GROUP_SIZE, 2):
                packed[r, (g * GROUP_SIZE + i) // 2] = qs[i] | (qs[i + 1] << 4)

    return (
        packed.reshape(*leading, dim // 2),
        scale.reshape(*leading, groups),
        offset.reshape(*leading, groups),
        deq.reshape(*leading, dim),
    )


class KvQuant(unittest.TestCase):
    def test_matches_scalar_oracle_arbitrary_leading_dims(self):
        rng = np.random.default_rng(401)
        shapes = [
            (32,),
            (1, 32),
            (5, 128),
            (2, 3, 64),
            (2, 4, 2, 128),
        ]
        for shape in shapes:
            x = rng.normal(0.0, 2.5, size=shape).astype(np.float32)
            # Inject an outlier and negative values in the last group.
            x.reshape(-1, shape[-1])[0, -1] = 35.0
            if x.reshape(-1, shape[-1]).shape[0] > 1:
                x.reshape(-1, shape[-1])[1, 0] = -27.5
            x_copy = x.copy()

            packed, scale, offset = quantize(x)
            got_deq = dequantize(packed, scale, offset)
            exp_p, exp_s, exp_o, exp_deq = _scalar_quantize_dequantize_oracle(x)

            leading = shape[:-1]
            dim = shape[-1]
            groups = dim // GROUP_SIZE
            self.assertEqual(packed.dtype, np.uint8)
            self.assertEqual(scale.dtype, np.float16)
            self.assertEqual(offset.dtype, np.float16)
            self.assertEqual(got_deq.dtype, np.float32)
            self.assertEqual(packed.shape, (*leading, dim // 2))
            self.assertEqual(scale.shape, (*leading, groups))
            self.assertEqual(offset.shape, (*leading, groups))
            self.assertEqual(got_deq.shape, shape)
            self.assertEqual(
                packed.nbytes + scale.nbytes + offset.nbytes,
                scale.size * BYTES_PER_GROUP,
            )

            np.testing.assert_array_equal(packed, exp_p)
            np.testing.assert_array_equal(scale.view(np.uint16), exp_s.view(np.uint16))
            np.testing.assert_array_equal(offset.view(np.uint16), exp_o.view(np.uint16))
            np.testing.assert_array_equal(
                got_deq.view(np.uint32), exp_deq.view(np.uint32)
            )
            np.testing.assert_array_equal(x, x_copy)

    def test_constant_zero_signed_zero_and_negative_vectors(self):
        cases = np.stack(
            [
                np.zeros(32, dtype=np.float32),  # all +0.0
                np.full(32, -0.0, dtype=np.float32),  # all -0.0
                np.full(32, 3.25, dtype=np.float32),  # constant positive
                np.full(32, -7.5, dtype=np.float32),  # constant negative
                np.full(32, 2.0**-30, dtype=np.float32),  # tiny constant sub-scale
                np.full(32, -(2.0**-30), dtype=np.float32),  # tiny negative constant
            ]
        )
        packed, scale, offset = quantize(cases)
        got_deq = dequantize(packed, scale, offset)
        exp_p, exp_s, exp_o, exp_deq = _scalar_quantize_dequantize_oracle(cases)

        np.testing.assert_array_equal(packed, exp_p)
        np.testing.assert_array_equal(scale.view(np.uint16), exp_s.view(np.uint16))
        np.testing.assert_array_equal(offset.view(np.uint16), exp_o.view(np.uint16))
        np.testing.assert_array_equal(got_deq.view(np.uint32), exp_deq.view(np.uint32))

        # All-zero group uses MIN_SCALE floor and decodes to exact 0.
        self.assertEqual(np.float32(scale[0, 0]), MIN_SCALE)
        self.assertEqual(int(scale[0, 0].view(np.uint16)), 0x0001)
        self.assertEqual(int(offset[0, 0].view(np.uint16)), 0x0000)
        self.assertTrue(np.all(packed[0] == 0))
        self.assertTrue(np.all(got_deq[0] == 0.0))

        # Signed zero keeps sign bit in offset and dequantized output.
        self.assertEqual(int(offset[1, 0].view(np.uint16)), 0x8000)
        self.assertTrue(np.all(got_deq[1] == 0.0))

        # Constant negative vector uses abs(high) span, not zero span.
        self.assertGreater(float(scale[3, 0]), 0.0)
        self.assertLess(float(offset[3, 0]), 0.0)
        np.testing.assert_allclose(got_deq[3], -7.5, rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(got_deq[2], 3.25, rtol=1e-3, atol=1e-3)

    def test_rtne_ties_and_even_low_packing(self):
        # Exact integer grid: scale = 1.0, offset = 0.0, midpoint ties exercise RTNE.
        x = np.zeros((2, 32), dtype=np.float32)
        x[0, :16] = np.arange(16, dtype=np.float32)
        x[0, 16:20] = [0.5, 1.5, 2.5, 3.5]
        x[0, 20:24] = [4.5, 5.5, 14.5, 15.0]
        # Negative shifted exact grid: scale = 1.0, offset = -15.0.
        x[1, :4] = [-15.0, -14.5, -13.5, -12.5]
        x[1, 4:8] = [-11.5, -0.5, -1.5, 0.0]

        packed, scale, offset = quantize(x)
        got_deq = dequantize(packed, scale, offset)
        exp_p, _exp_s, _exp_o, exp_deq = _scalar_quantize_dequantize_oracle(x)

        np.testing.assert_array_equal(scale, [[1.0], [1.0]])
        np.testing.assert_array_equal(offset, [[0.0], [-15.0]])
        np.testing.assert_array_equal(packed, exp_p)
        np.testing.assert_array_equal(got_deq, exp_deq)

        # Even index low nibble, odd index high nibble: (0, 1) -> 0x10, (14, 15) -> 0xFE.
        expected_first_8_bytes = np.array(
            [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE], dtype=np.uint8
        )
        np.testing.assert_array_equal(packed[0, :8], expected_first_8_bytes)
        # Midpoints 0.5->0, 1.5->2, 2.5->2, 3.5->4 => bytes [0x20, 0x42].
        np.testing.assert_array_equal(packed[0, 8:10], [0x20, 0x42])
        # Midpoints 4.5->4, 5.5->6, 14.5->14, 15.0->15 => bytes [0x64, 0xFE].
        np.testing.assert_array_equal(packed[0, 10:12], [0x64, 0xFE])
        # Exact recovery on exact grid entries 0..15.
        np.testing.assert_array_equal(got_deq[0, :16], np.arange(16, dtype=np.float32))

    def test_dequantize_all_256_bytes(self):
        # 256 unique bytes -> 16 groups of 16 bytes (512 elements).
        packed = np.arange(256, dtype=np.uint8).reshape(16, 16)
        scale = np.ones((16, 1), dtype=np.float16)
        offset = np.zeros((16, 1), dtype=np.float16)
        out = dequantize(packed, scale, offset)
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.shape, (16, 32))
        np.testing.assert_array_equal(out[:, 0::2], (packed & 0x0F).astype(np.float32))
        np.testing.assert_array_equal(out[:, 1::2], (packed >> 4).astype(np.float32))

    def test_subnormal_scale_and_clamping(self):
        x = np.zeros((2, 32), dtype=np.float32)
        # Group 0: span = 15 * 2^-24 -> scale == 2^-24 exact.
        x[0, -1] = np.float32(15.0 * 2.0**-24)
        # Group 1: span = 1.0 -> fp16(1/15) rounds slightly down so high can overshoot 15 before clamp.
        x[1, 0] = -1.0
        x[1, 1] = 0.0
        x[1, 2:] = np.linspace(-1.0, 0.0, 30, dtype=np.float32)

        packed, scale, offset = quantize(x)
        got_deq = dequantize(packed, scale, offset)
        exp_p, exp_s, exp_o, exp_deq = _scalar_quantize_dequantize_oracle(x)

        self.assertEqual(np.float32(scale[0, 0]), MIN_SCALE)
        self.assertEqual(int(packed[0, 15] >> 4), 15)
        np.testing.assert_array_equal(packed, exp_p)
        np.testing.assert_array_equal(scale.view(np.uint16), exp_s.view(np.uint16))
        np.testing.assert_array_equal(offset.view(np.uint16), exp_o.view(np.uint16))
        np.testing.assert_array_equal(got_deq.view(np.uint32), exp_deq.view(np.uint32))

    def test_group_boundary_isolation(self):
        x = np.zeros((2, 96), dtype=np.float32)
        # Group 0: tiny values; Group 1: large outlier; Group 2: negative values.
        x[:, :32] = np.linspace(0.0, 1.0, 32, dtype=np.float32)
        x[:, 32:64] = np.linspace(-100.0, 200.0, 32, dtype=np.float32)
        x[:, 64:] = np.linspace(-5.0, -2.0, 32, dtype=np.float32)

        packed, scale, offset = quantize(x)
        got_deq = dequantize(packed, scale, offset)
        exp_p, exp_s, exp_o, exp_deq = _scalar_quantize_dequantize_oracle(x)

        np.testing.assert_array_equal(packed, exp_p)
        np.testing.assert_array_equal(scale.view(np.uint16), exp_s.view(np.uint16))
        np.testing.assert_array_equal(offset.view(np.uint16), exp_o.view(np.uint16))
        np.testing.assert_array_equal(got_deq.view(np.uint32), exp_deq.view(np.uint32))

        # Quantizing one group alone matches the slice inside a multi-group tensor.
        p1, s1, o1 = quantize(x[:, 32:64])
        np.testing.assert_array_equal(packed[:, 16:32], p1)
        np.testing.assert_array_equal(scale[:, 1:2].view(np.uint16), s1.view(np.uint16))
        np.testing.assert_array_equal(
            offset[:, 1:2].view(np.uint16), o1.view(np.uint16)
        )

        # Error per group is bounded by roughly one quantization step (scale).
        for g in range(3):
            step = scale[:, g : g + 1].astype(np.float32)
            err = np.abs(
                got_deq[:, g * 32 : (g + 1) * 32] - x[:, g * 32 : (g + 1) * 32]
            )
            self.assertTrue(np.all(err <= step * 1.1))

    def test_accepts_other_real_dtypes_and_empty_leading_dims(self):
        # float16 and float64 inputs and Python lists.
        base = np.linspace(-3.0, 3.0, 64, dtype=np.float32).reshape(2, 32)
        p32, s32, o32 = quantize(base)
        for src in (base.astype(np.float16), base.astype(np.float64), base.tolist()):
            p, s, o = quantize(src)
            self.assertEqual(p.dtype, np.uint8)
            self.assertEqual(s.dtype, np.float16)
            self.assertEqual(o.dtype, np.float16)
            np.testing.assert_array_equal(p, p32)
            np.testing.assert_array_equal(s.view(np.uint16), s32.view(np.uint16))
            np.testing.assert_array_equal(o.view(np.uint16), o32.view(np.uint16))

        # Empty leading dimensions.
        for shape in ((0, 32), (2, 0, 128)):
            empty = np.zeros(shape, dtype=np.float32)
            p, s, o = quantize(empty)
            d = dequantize(p, s, o)
            self.assertEqual(p.shape, (*shape[:-1], shape[-1] // 2))
            self.assertEqual(s.shape, (*shape[:-1], shape[-1] // GROUP_SIZE))
            self.assertEqual(o.shape, (*shape[:-1], shape[-1] // GROUP_SIZE))
            self.assertEqual(d.shape, shape)
            self.assertEqual(d.dtype, np.float32)

    def test_quantize_validation_and_overflow(self):
        for bad in (
            np.float32(1.0),  # 0-D
            np.zeros((2, 0), dtype=np.float32),  # empty last dim
            np.zeros(31, dtype=np.float32),  # not divisible by 32
            np.zeros((1, 2, 33), dtype=np.float32),
        ):
            with self.assertRaises(ValueError):
                quantize(bad)

        for bad_val in (np.nan, np.inf, -np.inf):
            x = np.zeros((1, 32), dtype=np.float32)
            x[0, 17] = bad_val
            with self.assertRaises(ValueError):
                quantize(x)

        # Scale overflow: span / 15 >= 65520.
        big_span = np.zeros((1, 32), dtype=np.float32)
        big_span[0, 0] = -6e5
        big_span[0, 1] = 6e5
        with self.assertRaises(ValueError):
            quantize(big_span)

        # Scale overflow on huge constant vector (abs(high) / 15 >= 65520).
        big_const = np.full((1, 32), -1e6, dtype=np.float32)
        with self.assertRaises(ValueError):
            quantize(big_const)

        # Near-constant high-magnitude groups widen the scale so the
        # offset fits in FP16 instead of overflowing.
        for fill, first in ((100.0, 100.001), (-100.0, -100.001)):
            x = np.full((1, 32), fill, dtype=np.float32)
            x[0, 0] = first
            p, s, o = quantize(x)
            self.assertTrue(math.isfinite(float(s[0, 0])))
            self.assertTrue(math.isfinite(float(o[0, 0])))
            low = np.min(x)
            expected_scale = (np.abs(low) / np.float32(65000.0)).astype(np.float16)
            self.assertEqual(s[0, 0], expected_scale)
            expected_offset = (low / expected_scale.astype(np.float32)).astype(np.float16)
            self.assertEqual(o[0, 0], expected_offset)
            d = dequantize(p, s, o)
            np.testing.assert_allclose(d, x, atol=0.01, rtol=0.0)

        # Just under FP16 scale overflow limit stays valid.
        max_ok = np.zeros((1, 32), dtype=np.float32)
        max_ok[0, 0] = np.float32(65504.0 * 15.0)
        p, s, o = quantize(max_ok)
        self.assertTrue(math.isfinite(float(s[0, 0])))
        self.assertTrue(math.isfinite(float(o[0, 0])))
        self.assertEqual(int(p[0, 0] & 0x0F), 15)

    def test_dequantize_validation(self):
        p = np.zeros((2, 1, 32), dtype=np.uint8)
        s = np.ones((2, 1, 2), dtype=np.float16)
        o = np.zeros((2, 1, 2), dtype=np.float16)

        for bad_p in (
            np.uint8(0),
            np.zeros((2, 0), dtype=np.uint8),
            np.zeros((2, 15), dtype=np.uint8),
            p.astype(np.int8),
            p.view(np.uint16),
        ):
            with self.assertRaises(ValueError):
                dequantize(bad_p, s, o)

        for invalid_scale in (s * 0, -s):
            with self.assertRaises(ValueError):
                dequantize(p, invalid_scale, o)

        for bad_meta in (
            s[..., :1],
            s.reshape(2, 2),
            s.astype(np.float32),
            np.full_like(s, np.nan),
            np.full_like(s, np.inf),
            np.full_like(s, -np.inf),
        ):
            with self.assertRaises(ValueError):
                dequantize(p, bad_meta, o)
            with self.assertRaises(ValueError):
                dequantize(p, s, bad_meta)
