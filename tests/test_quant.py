import unittest

import numpy as np

from tools.quant import activation, interleave, project


class Quant(unittest.TestCase):
    def test_nibbles(self):
        packed = np.tile(np.array([[0x10, 0x32, 0x54, 0x76]], "u1"), (1, 32))
        expected = np.tile(np.array([[0x40, 0x51, 0x62, 0x73]], "u1"), (1, 32))
        np.testing.assert_array_equal(interleave(packed), expected)
        with self.assertRaises(ValueError):
            interleave(packed[:, :-1])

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
        np.testing.assert_allclose(project(interleave(packed), s, o, x), expected,
                                   rtol=1e-5, atol=1e-5)
