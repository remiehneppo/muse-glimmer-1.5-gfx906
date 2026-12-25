import unittest

import numpy as np

from tools.quant import activation, deinterleave, group_sums, interleave, project


class Quant(unittest.TestCase):
    def test_nibbles(self):
        packed = np.tile(np.array([[0x10, 0x32, 0x54, 0x76]], "u1"), (1, 32))
        expected = np.tile(np.array([[0x40, 0x51, 0x62, 0x73]], "u1"), (1, 32))
        native = interleave(packed)
        np.testing.assert_array_equal(native, expected)
        np.testing.assert_array_equal(deinterleave(native), packed)
        self.assertFalse(np.array_equal(interleave(native), packed))
        with self.assertRaises(ValueError):
            interleave(packed[:, :-1])
        with self.assertRaises(ValueError):
            deinterleave(native[:, :-1])
        for bad in (
            packed.reshape(-1),
            packed[:, None, :],
            packed.astype(np.int8),
            packed.view(np.uint16),
        ):
            with self.assertRaises(ValueError):
                deinterleave(bad)

    def test_deinterleave_all_bytes_and_shapes(self):
        base = np.arange(256, dtype=np.uint8)
        all_slots = np.stack(
            [np.roll(base, shift)[:128] for shift in range(4)]
            + [np.roll(base, shift)[128:] for shift in range(4)]
        )
        all_slots_before = all_slots.copy()
        native = interleave(all_slots)
        restored = deinterleave(native)
        self.assertEqual(restored.dtype, np.uint8)
        np.testing.assert_array_equal(restored, all_slots_before)
        np.testing.assert_array_equal(
            interleave(deinterleave(all_slots)), all_slots_before
        )
        np.testing.assert_array_equal(all_slots, all_slots_before)

        rng = np.random.default_rng(105)
        for k, n in ((256, 1), (4096, 3), (6656, 17), (19968, 5)):
            packed = rng.integers(0, 256, (n, k // 2), dtype=np.uint8)
            packed[-1, -1] = 0xFA
            packed[-1, -128] = 0x5C
            scale = rng.uniform(0.001, 1.0, (n, k // 256)).astype(np.float16)
            offset = rng.uniform(-16.0, 16.0, (n, k // 256)).astype(np.float16)
            scale[-1, -1] = np.float16(-0.0)
            offset[-1, -1] = np.float16(2**-24)
            packed_bytes = packed.tobytes()
            scale_bits = scale.view(np.uint16).copy()
            offset_bits = offset.view(np.uint16).copy()

            native = interleave(packed)
            restored = deinterleave(native)

            self.assertEqual(restored.shape, packed.shape)
            self.assertEqual(restored.dtype, np.uint8)
            self.assertEqual(restored.tobytes(), packed_bytes)
            self.assertEqual(packed.tobytes(), packed_bytes)
            np.testing.assert_array_equal(scale.view(np.uint16), scale_bits)
            np.testing.assert_array_equal(offset.view(np.uint16), offset_bits)

    def test_activation_and_group_sums_reference(self):
        def reference(x_f32):
            rows, cols = x_f32.shape
            ref_scale = np.empty((rows, 1), dtype=np.float16)
            ref_q = np.empty((rows, cols), dtype=np.int8)
            ref_sums = np.empty((rows, cols // 256), dtype=np.int32)
            for m in range(rows):
                amax = np.float32(0.0)
                for c in range(cols):
                    v = np.float32(abs(x_f32[m, c]))
                    amax = max(amax, v)
                s = np.float16(
                    max(np.float32(amax) / np.float32(127.0), np.float32(2**-24))
                )
                ref_scale[m, 0] = s
                s_f32 = np.float32(s)
                for g in range(cols // 256):
                    acc = 0
                    base = g * 256
                    for i in range(256):
                        r = int(
                            np.clip(
                                np.rint(np.float32(x_f32[m, base + i]) / s_f32),
                                -127,
                                127,
                            )
                        )
                        ref_q[m, base + i] = np.int8(r)
                        acc += r
                    ref_sums[m, g] = np.int32(acc)
            return ref_q, ref_scale, ref_sums

        rng = np.random.default_rng(103)
        for k in (4096, 6656, 19968):
            x = rng.normal(0.0, 3.0, (5, k)).astype(np.float32)
            x[0] = 0.0
            x[0, 0] = -0.0
            x[1] = np.float32(2**-24)
            x[1, :10] = np.float32(180 * 2**-24)
            x[1, 256:266] = np.float32(-180 * 2**-24)
            x[2, :4] = [-2.5, -1.5, 0.5, 1.5]
            x[2, -1] = 127.0
            x[3, :256] = 100.0
            x[3, -256:] = -100.0

            q, scale = activation(x)
            sums = group_sums(q)
            ref_q, ref_scale, ref_sums = reference(x)

            self.assertEqual(scale.dtype, np.float16)
            self.assertEqual(q.dtype, np.int8)
            self.assertEqual(sums.dtype, np.int32)
            self.assertEqual(sums.shape, (x.shape[0], k // 256))
            np.testing.assert_array_equal(
                scale.view(np.uint16), ref_scale.view(np.uint16)
            )
            np.testing.assert_array_equal(q.view(np.uint8), ref_q.view(np.uint8))
            np.testing.assert_array_equal(
                sums.view(np.uint32), ref_sums.view(np.uint32)
            )

    def test_activation_scale_overflow_and_group_sums_validation(self):
        x = np.zeros((2, 256), dtype=np.float32)
        x[0, 0] = np.float32(65504.0 * 127.0)
        x[1, 0] = np.float32(-8321039.0)
        q, scale = activation(x)
        np.testing.assert_array_equal(
            scale.view(np.uint16), np.array([[0x7BFF], [0x7BFF]], np.uint16)
        )
        np.testing.assert_array_equal(q[:, 0], [127, -127])
        np.testing.assert_array_equal(group_sums(q), [[127], [-127]])

        for bad_val in (
            np.float32(65520.0 * 127.0),
            np.float32(-65520.0 * 127.0),
            np.float32(1e7),
            np.float32(np.inf),
            np.float32(-np.inf),
            np.float32(np.nan),
        ):
            y = np.zeros((1, 256), dtype=np.float32)
            y[0, -1] = bad_val
            with self.assertRaises(ValueError):
                activation(y)

        extreme = np.full((3, 512), 127, dtype=np.int8)
        extreme[1] = -127
        extreme[2, ::2] = -127
        np.testing.assert_array_equal(
            group_sums(extreme), [[32512, 32512], [-32512, -32512], [0, 0]]
        )

        for bad_q in (
            np.zeros(256, dtype=np.int8),
            np.zeros((1, 1, 256), dtype=np.int8),
            np.zeros((1, 0), dtype=np.int8),
            np.zeros((1, 255), dtype=np.int8),
            np.zeros((1, 256), dtype=np.uint8),
            np.zeros((1, 256), dtype=np.int32),
        ):
            with self.assertRaises(ValueError):
                group_sums(bad_q)

    def test_token_scale(self):
        x = np.zeros((2, 512), "f4")
        x[0, :4] = [-2.5, -1.5, 0.5, 1.5]
        x[0, -1] = 127
        q, s = activation(x)
        np.testing.assert_array_equal(s, [[1], [2**-24]])
        np.testing.assert_array_equal(q[0, :4], [-2, -2, 0, 2])
        self.assertFalse(q[1].any())
        x[1, 0] = np.nan
        with self.assertRaises(ValueError):
            activation(x)

    def test_subnormal_scale_clips_both_signs(self):
        x = np.zeros((1, 256), "f4")
        x[0, :2] = np.array([180, -180]) * 2**-24
        q, s = activation(x)
        self.assertEqual(s.item(), 2**-24)
        np.testing.assert_array_equal(q[0, :2], [127, -127])

    def test_projection_against_dense(self):
        rng = np.random.default_rng(906)
        q = rng.integers(0, 16, (5, 512), dtype="u1")
        packed = q[:, ::2] | (q[:, 1::2] << 4)
        s = rng.uniform(0.001, 0.1, (5, 2)).astype("f2")
        o = rng.uniform(-10, -4, (5, 2)).astype("f2")
        x = rng.normal(size=(4, 512)).astype("f4")
        x[0] = -1
        a, sx = activation(x)
        w = (q.astype("f8") + o.repeat(256, axis=1)) * s.repeat(256, axis=1)
        expected = (a.astype("f8") * sx) @ w.T
        np.testing.assert_allclose(
            project(interleave(packed), s, o, x), expected, rtol=1e-5, atol=1e-5
        )

    def test_projection_last_group_and_invalid_metadata(self):
        for k in (4096, 6656, 19968):
            weights = np.zeros((1, k // 2), "u1")
            weights[0, -1] = 0xF0
            x = np.zeros((1, k), "f4")
            x[0, -1] = 127
            scale = np.ones((1, k // 256), "f2")
            offset = np.zeros_like(scale)
            offset[0, -1] = -0.5
            self.assertEqual(project(weights, scale, offset, x).item(), 127 * 14.5)
            for invalid in (scale[:, :-1], scale.astype("f4"), np.full_like(scale, np.nan)):
                with self.assertRaises(ValueError):
                    project(weights, invalid, offset, x)
                with self.assertRaises(ValueError):
                    project(weights, scale, invalid, x)
