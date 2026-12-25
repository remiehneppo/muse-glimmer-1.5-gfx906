import unittest

import numpy as np

from tools.quant import deinterleave, interleave
from tools.rows import GROUP_SIZE, QuantMatrix
from tools.weight_layout import encode

METADATA_MODES = ("split", "paired")
ORDER_MODES = ("row", "group")


def _make_matrix(rows, groups):
    """Build a QuantMatrix with unique byte/FP16 bit patterns including signed zeros."""
    half_k = groups * (GROUP_SIZE // 2)
    r = np.arange(rows, dtype=np.uint32)[:, None]
    c = np.arange(half_k, dtype=np.uint32)[None, :]
    packed = ((r * 73 + c * 19 + 0x5A) & 0xFF).astype(np.uint8)
    # Stamp row-identifying header and distinct nibble values for interleave checks.
    header = np.array([0x10, 0x32, 0x54, 0x76], dtype=np.uint8)
    packed[:, :4] = (header[None, :] ^ (r & 0xFF).astype(np.uint8)) & 0xFF

    g = np.arange(groups, dtype=np.uint32)[None, :]
    # Construct varied finite/special FP16 bit patterns including +0.0 and -0.0.
    scale_bits = (0x3C00 + r * 257 + g * 31).astype(np.uint16)
    offset_bits = (0xB800 ^ ((r * 131 + g * 17) & 0x7FFF)).astype(np.uint16)

    scale_bits[0, 0] = np.uint16(0x0000)  # +0.0
    offset_bits[0, 0] = np.uint16(0x8000)  # -0.0
    if rows > 1:
        scale_bits[-1, -1] = np.uint16(0x8000)  # -0.0
        offset_bits[-1, -1] = np.uint16(0x0000)  # +0.0
    if groups > 1:
        scale_bits[0, 1] = np.uint16(0x0001)  # min positive subnormal
        offset_bits[0, 1] = np.uint16(0x8001)  # min negative subnormal
        scale_bits[-1, 0] = np.uint16(0x7E01)  # quiet NaN with payload
        offset_bits[-1, 0] = np.uint16(0xFC00)  # -inf

    return QuantMatrix(
        packed,
        scale_bits.view(np.float16),
        offset_bits.view(np.float16),
    )


def _assert_matrix_bits_equal(tc, actual, expected):
    tc.assertIsInstance(actual, QuantMatrix)
    tc.assertEqual(actual.packed.shape, expected.packed.shape)
    tc.assertEqual(actual.scale.shape, expected.scale.shape)
    tc.assertEqual(actual.offset.shape, expected.offset.shape)
    tc.assertEqual(actual.packed.dtype, np.uint8)
    tc.assertEqual(actual.scale.dtype, np.float16)
    tc.assertEqual(actual.offset.dtype, np.float16)
    tc.assertEqual(actual.packed.tobytes(), expected.packed.tobytes())
    np.testing.assert_array_equal(
        actual.scale.view(np.uint16), expected.scale.view(np.uint16)
    )
    np.testing.assert_array_equal(
        actual.offset.view(np.uint16), expected.offset.view(np.uint16)
    )


class WeightLayout(unittest.TestCase):
    def test_physical_layout_and_nbytes(self):
        for rows, groups in ((1, 1), (1, 4), (4, 1), (5, 3)):
            matrix = _make_matrix(rows, groups)
            interleaved = interleave(matrix.packed).reshape(rows, groups, 128)
            scale_bits = matrix.scale.view(np.uint16)
            offset_bits = matrix.offset.view(np.uint16)

            for metadata in METADATA_MODES:
                for order in ORDER_MODES:
                    with self.subTest(
                        rows=rows, groups=groups, metadata=metadata, order=order
                    ):
                        encoded = encode(matrix, metadata, order)

                        self.assertIsInstance(encoded.codes, np.ndarray)
                        self.assertEqual(encoded.codes.dtype, np.uint8)
                        self.assertTrue(encoded.codes.flags.c_contiguous)

                        self.assertIsInstance(encoded.params, np.ndarray)
                        self.assertEqual(encoded.params.dtype, np.float16)
                        self.assertTrue(encoded.params.flags.c_contiguous)

                        self.assertIsInstance(encoded.nbytes, int)
                        self.assertEqual(
                            encoded.nbytes,
                            encoded.codes.nbytes + encoded.params.nbytes,
                        )

                        if order == "row":
                            expected_codes = interleaved
                            s_bits, o_bits = scale_bits, offset_bits
                        else:
                            expected_codes = np.transpose(interleaved, (1, 0, 2))
                            s_bits, o_bits = scale_bits.T, offset_bits.T

                        expected_codes = np.ascontiguousarray(expected_codes)
                        self.assertEqual(encoded.codes.shape, expected_codes.shape)
                        self.assertEqual(
                            encoded.codes.tobytes(), expected_codes.tobytes()
                        )

                        if metadata == "split":
                            expected_params_bits = np.ascontiguousarray(
                                np.stack((s_bits, o_bits), axis=0)
                            )
                        else:
                            expected_params_bits = np.ascontiguousarray(
                                np.stack((s_bits, o_bits), axis=-1)
                            )

                        self.assertEqual(
                            encoded.params.shape, expected_params_bits.shape
                        )
                        self.assertEqual(
                            encoded.params.view(np.uint16).tobytes(),
                            expected_params_bits.tobytes(),
                        )

    def test_exact_bit_recovery_and_read_order(self):
        matrix = _make_matrix(6, 3)
        index_cases = (
            np.arange(matrix.rows, dtype=np.int64),
            np.arange(matrix.rows - 1, -1, -1, dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([5, 0, 5, 2, 0, 3, 2], dtype=np.int32),
            np.array([4, 4, 1], dtype=np.uint8),
            [5, 1, 5, 0],
        )

        for metadata in METADATA_MODES:
            for order in ORDER_MODES:
                encoded = encode(matrix, metadata, order)
                for indices in index_cases:
                    with self.subTest(metadata=metadata, order=order, indices=indices):
                        idx = np.asarray(indices, dtype=np.int64)
                        expected = QuantMatrix(
                            matrix.packed[idx],
                            matrix.scale[idx],
                            matrix.offset[idx],
                        )
                        got = encoded.read(indices)
                        _assert_matrix_bits_equal(self, got, expected)

    def test_signed_zero_and_interleave_round_trip(self):
        packed = np.tile(np.array([[0x10, 0x32, 0x54, 0x76]], dtype=np.uint8), (2, 32))
        packed[1] ^= 0xFF
        scale = np.array([[+0.0], [-0.0]], dtype=np.float16)
        offset = np.array([[-0.0], [+0.0]], dtype=np.float16)
        matrix = QuantMatrix(packed, scale, offset)

        for metadata in METADATA_MODES:
            for order in ORDER_MODES:
                with self.subTest(metadata=metadata, order=order):
                    encoded = encode(matrix, metadata, order)
                    params_bits = encoded.params.view(np.uint16)

                    # Verify codes are stored interleaved rather than Meta even/odd order.
                    native_row0 = interleave(packed[:1]).reshape(128)
                    stored_row0 = encoded.codes[0, 0]
                    np.testing.assert_array_equal(stored_row0, native_row0)
                    self.assertFalse(np.array_equal(stored_row0, packed[0, :128]))
                    np.testing.assert_array_equal(
                        deinterleave(stored_row0[None, :]), packed[:1]
                    )

                    # Verify signed zero bit patterns directly in encoded params.
                    a, b = (0, 1) if order == "group" else (1, 0)
                    if metadata == "split":
                        self.assertEqual(int(params_bits[0, 0, 0]), 0x0000)
                        self.assertEqual(int(params_bits[1, 0, 0]), 0x8000)
                        self.assertEqual(int(params_bits[0, a, b]), 0x8000)
                        self.assertEqual(int(params_bits[1, a, b]), 0x0000)
                    else:
                        self.assertEqual(int(params_bits[0, 0, 0]), 0x0000)
                        self.assertEqual(int(params_bits[0, 0, 1]), 0x8000)
                        self.assertEqual(int(params_bits[a, b, 0]), 0x8000)
                        self.assertEqual(int(params_bits[a, b, 1]), 0x0000)

                    recovered = encoded.read(np.array([1, 0, 1], dtype=np.int64))
                    expected = QuantMatrix(
                        packed[[1, 0, 1]],
                        scale[[1, 0, 1]],
                        offset[[1, 0, 1]],
                    )
                    _assert_matrix_bits_equal(self, recovered, expected)

    def test_invalid_modes(self):
        matrix = _make_matrix(2, 2)
        for bad_metadata in ("", "row", "group", "SPLIT", "interleaved", None):
            with self.subTest(bad_metadata=bad_metadata), self.assertRaises(ValueError):
                encode(matrix, bad_metadata, "row")
        for bad_order in ("", "split", "paired", "ROW", "col", None):
            with self.subTest(bad_order=bad_order), self.assertRaises(ValueError):
                encode(matrix, "split", bad_order)

    def test_invalid_indices(self):
        matrix = _make_matrix(4, 2)
        bad_cases = (
            [],
            np.array([], dtype=np.int64),
            [-1],
            [0, -2],
            [4],
            [0, 5],
            0,
            [[0, 1]],
            np.array([[0], [1]], dtype=np.int64),
            [0.0, 1.0],
            np.array([0.0], dtype=np.float32),
            [True, False],
            np.array([True], dtype=np.bool_),
            ["0"],
            [0 + 0j],
        )

        for metadata in METADATA_MODES:
            for order in ORDER_MODES:
                encoded = encode(matrix, metadata, order)
                for bad in bad_cases:
                    with (
                        self.subTest(metadata=metadata, order=order, indices=bad),
                        self.assertRaises(ValueError),
                    ):
                        encoded.read(bad)


class AuditLayout(unittest.TestCase):
    def test_corruption_is_detected(self):
        from tools.audit_layout import check_loads, check_rows

        matrix = _make_matrix(5, 3)
        for order in ORDER_MODES:
            layout = encode(matrix, "split", order)
            self.assertEqual(
                check_loads(matrix, layout), {"32": 32, "64": 16, "128": 8}
            )
            layout.codes.flat[-1] ^= 1
            with self.assertRaisesRegex(ValueError, "load"):
                check_loads(matrix, layout)
            layout.codes.flat[-1] ^= 1
            layout.params.view("u2").flat[-1] ^= 1
            with self.assertRaisesRegex(ValueError, "offset"):
                check_rows(matrix, layout, np.arange(matrix.rows))

    def test_extra_bytes_reuse_codes_only_for_unchanged_order(self):
        from tools.audit_layout import audit

        matrix = _make_matrix(5, 3)
        for op, order, extra in (
            ("head", "row", 4),
            ("head", "group", 132),
            ("gate_up_split", "row", 132),
        ):
            result = audit(op, matrix, "split", order, None)
            self.assertEqual(result["extra_bytes_if_retained"], 5 * 3 * extra)
