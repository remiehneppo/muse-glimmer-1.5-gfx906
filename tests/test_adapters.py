import math
import struct
import unittest

import numpy as np

from tools.adapters import coefficient, gguf

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGUF_TYPE_FLOAT64 = 12


def _align_up(value: int, align: int = GGUF_ALIGN) -> int:
    return (value + align - 1) // align * align


def _pack_str(value: str | bytes) -> bytes:
    raw = value.encode("utf-8") if isinstance(value, str) else value
    return struct.pack("<Q", len(raw)) + raw


def _pack_kv(key: str, value_type: int, payload: bytes) -> bytes:
    return _pack_str(key) + struct.pack("<I", value_type) + payload


def _kv_str(key: str, value: str | bytes) -> bytes:
    return _pack_kv(key, GGUF_TYPE_STRING, _pack_str(value))


def _kv_f32(key: str, value: float) -> bytes:
    return _pack_kv(key, GGUF_TYPE_FLOAT32, struct.pack("<f", value))


def _kv_u32(key: str, value: int) -> bytes:
    return _pack_kv(key, GGUF_TYPE_UINT32, struct.pack("<I", value))


def _kv_f64(key: str, value: float) -> bytes:
    return _pack_kv(key, GGUF_TYPE_FLOAT64, struct.pack("<d", value))


def _base_metadata(alpha_key: str = "adapter.lora.alpha", alpha: float = 16.0):
    return [
        _kv_str("general.architecture", "muse-glimmer"),
        _kv_str("general.type", "adapter"),
        _kv_str("adapter.type", "lora"),
        _kv_f32(alpha_key, alpha),
    ]


def _pack_tensor_info(
    name: str | bytes, dims: tuple[int, ...], ggml_type: int, offset: int
) -> bytes:
    return (
        _pack_str(name)
        + struct.pack("<I", len(dims))
        + struct.pack(f"<{len(dims)}Q", *dims)
        + struct.pack("<IQ", ggml_type, offset)
    )


def _tensor_payload(arr: np.ndarray, ggml_type: int = GGML_TYPE_F32) -> bytes:
    if ggml_type == GGML_TYPE_F32:
        return np.ascontiguousarray(arr, dtype="<f4").tobytes()
    if ggml_type == GGML_TYPE_F16:
        return np.ascontiguousarray(arr, dtype="<f2").tobytes()
    raise AssertionError(f"unsupported test ggml_type: {ggml_type}")


def _build_gguf(
    tensors: list[
        tuple[str | bytes, np.ndarray, tuple[int, ...] | None, int, int | None]
    ],
    *,
    metadata: list[bytes] | None = None,
    alpha_key: str = "adapter.lora.alpha",
    alpha: float = 16.0,
    magic: bytes = GGUF_MAGIC,
    version: int = GGUF_VERSION,
    tensor_count: int | None = None,
    kv_count: int | None = None,
    raw_data: bytes | None = None,
) -> bytes:
    kvs = _base_metadata(alpha_key, alpha) if metadata is None else metadata
    info_parts = []
    data_buf = bytearray()
    cursor = 0
    for name, arr, dims, ggml_type, offset in tensors:
        gguf_dims = tuple(reversed(arr.shape)) if dims is None else dims
        if offset is None:
            offset = _align_up(cursor, GGUF_ALIGN)
            cursor = offset + len(_tensor_payload(arr, ggml_type))
        info_parts.append(_pack_tensor_info(name, gguf_dims, ggml_type, offset))
        if raw_data is None:
            payload = _tensor_payload(arr, ggml_type)
            end = offset + len(payload)
            if end > len(data_buf):
                data_buf.extend(b"\x00" * (end - len(data_buf)))
            data_buf[offset:end] = payload

    t_count = len(tensors) if tensor_count is None else tensor_count
    k_count = len(kvs) if kv_count is None else kv_count
    prefix = (
        magic
        + struct.pack("<IQQ", version, t_count, k_count)
        + b"".join(kvs)
        + b"".join(info_parts)
    )
    pad = _align_up(len(prefix), GGUF_ALIGN) - len(prefix)
    tail = bytes(data_buf) if raw_data is None else raw_data
    return prefix + (b"\x00" * pad) + tail


class TestAdapters(unittest.TestCase):
    def _sample(self):
        a = np.arange(6, dtype=np.float32).reshape(2, 3)
        b = (np.arange(8, dtype=np.float32).reshape(4, 2) - 3.0) * 0.25
        expected = {"lora.a": a.shape, "lora.b": b.shape}
        tensors = [
            ("lora.a", a, None, GGML_TYPE_F32, None),
            ("lora.b", b, None, GGML_TYPE_F32, None),
        ]
        return a, b, expected, tensors

    def test_gguf_valid_alpha_keys_and_transposition(self):
        a, b, expected, tensors = self._sample()
        for alpha_key, alpha in (
            ("adapter.lora.alpha", 16.0),
            ("adapter.lora_alpha", 8.5),
            ("adapter.lora.alpha", 0.0),
            ("adapter.lora_alpha", 0.0),
        ):
            with self.subTest(alpha_key=alpha_key, alpha=alpha):
                raw = _build_gguf(tensors, alpha_key=alpha_key, alpha=alpha)
                loaded, got_alpha = gguf(raw, expected, alpha_key)
                self.assertEqual(set(loaded.keys()), set(expected.keys()))
                self.assertEqual(got_alpha, alpha)
                self.assertIsInstance(got_alpha, float)
                for name, ref in (("lora.a", a), ("lora.b", b)):
                    arr = loaded[name]
                    self.assertEqual(arr.dtype, np.float32)
                    self.assertEqual(arr.shape, ref.shape)
                    np.testing.assert_array_equal(arr, ref)

    def test_gguf_rejects_unreversed_or_wrong_dims_and_rank(self):
        a, b, expected, _ = self._sample()
        bad_dims_cases = [
            # Unreversed numpy shape (2, 3) instead of GGUF (3, 2)
            ("lora.a", a, (2, 3), GGML_TYPE_F32, None),
            # Wrong dimension values
            ("lora.a", a, (6, 1), GGML_TYPE_F32, None),
            # Rank 1 and rank 3
            ("lora.a", a, (6,), GGML_TYPE_F32, None),
            ("lora.a", a, (3, 2, 1), GGML_TYPE_F32, None),
        ]
        for bad_a in bad_dims_cases:
            with self.subTest(dims=bad_a[2]):
                raw = _build_gguf([bad_a, ("lora.b", b, None, GGML_TYPE_F32, None)])
                with self.assertRaises(ValueError):
                    gguf(raw, expected, "adapter.lora.alpha")

    def test_gguf_malformed_header_and_metadata(self):
        _, _, expected, tensors = self._sample()
        valid_cases = [
            ("bad_magic", {"magic": b"GGUX"}),
            ("version_2", {"version": 2}),
            ("version_4", {"version": 4}),
            (
                "wrong_arch",
                {
                    "metadata": [
                        _kv_str("general.architecture", "llama"),
                        _kv_str("general.type", "adapter"),
                        _kv_str("adapter.type", "lora"),
                        _kv_f32("adapter.lora.alpha", 16.0),
                    ]
                },
            ),
            (
                "wrong_general_type",
                {
                    "metadata": [
                        _kv_str("general.architecture", "muse-glimmer"),
                        _kv_str("general.type", "model"),
                        _kv_str("adapter.type", "lora"),
                        _kv_f32("adapter.lora.alpha", 16.0),
                    ]
                },
            ),
            (
                "wrong_adapter_type",
                {
                    "metadata": [
                        _kv_str("general.architecture", "muse-glimmer"),
                        _kv_str("general.type", "adapter"),
                        _kv_str("adapter.type", "dora"),
                        _kv_f32("adapter.lora.alpha", 16.0),
                    ]
                },
            ),
            ("alpha_wrong_key", {"alpha_key": "adapter.lora_alpha"}),
            (
                "alpha_wrong_type_u32",
                {
                    "metadata": [
                        _kv_str("general.architecture", "muse-glimmer"),
                        _kv_str("general.type", "adapter"),
                        _kv_str("adapter.type", "lora"),
                        _kv_u32("adapter.lora.alpha", 16),
                    ]
                },
            ),
            (
                "alpha_wrong_type_f64",
                {
                    "metadata": [
                        _kv_str("general.architecture", "muse-glimmer"),
                        _kv_str("general.type", "adapter"),
                        _kv_str("adapter.type", "lora"),
                        _kv_f64("adapter.lora.alpha", 16.0),
                    ]
                },
            ),
            (
                "arch_wrong_type",
                {
                    "metadata": [
                        _kv_u32("general.architecture", 1),
                        _kv_str("general.type", "adapter"),
                        _kv_str("adapter.type", "lora"),
                        _kv_f32("adapter.lora.alpha", 16.0),
                    ]
                },
            ),
            (
                "invalid_metadata_type",
                {
                    "metadata": [
                        _kv_str("general.architecture", "muse-glimmer"),
                        _kv_str("general.type", "adapter"),
                        _kv_str("adapter.type", "lora"),
                        _pack_kv("adapter.lora.alpha", 99, b"\x00\x00\x00\x00"),
                    ]
                },
            ),
            (
                "invalid_utf8_value",
                {
                    "metadata": [
                        _kv_str("general.architecture", b"\xff\xfe"),
                        _kv_str("general.type", "adapter"),
                        _kv_str("adapter.type", "lora"),
                        _kv_f32("adapter.lora.alpha", 16.0),
                    ]
                },
            ),
        ]
        for label, kwargs in valid_cases:
            with self.subTest(case=label):
                raw = _build_gguf(tensors, **kwargs)
                with self.assertRaises(ValueError):
                    gguf(raw, expected, "adapter.lora.alpha")

    def test_gguf_missing_and_duplicate_metadata_or_tensors(self):
        a, b, expected, tensors = self._sample()
        missing_meta_cases = {
            "missing_arch": _base_metadata()[1:],
            "missing_general_type": [_base_metadata()[0], *_base_metadata()[2:]],
            "missing_adapter_type": [*_base_metadata()[:2], _base_metadata()[3]],
            "missing_alpha": _base_metadata()[:3],
            "duplicate_alpha": [*_base_metadata(), _kv_f32("adapter.lora.alpha", 8.0)],
            "duplicate_arch": [
                *_base_metadata(),
                _kv_str("general.architecture", "muse-glimmer"),
            ],
        }
        for label, metadata in missing_meta_cases.items():
            with self.subTest(case=label):
                raw = _build_gguf(tensors, metadata=metadata)
                with self.assertRaises(ValueError):
                    gguf(raw, expected, "adapter.lora.alpha")

        tensor_cases = {
            "missing_tensor": [("lora.a", a, None, GGML_TYPE_F32, None)],
            "extra_tensor": [
                *tensors,
                (
                    "lora.extra",
                    np.zeros((2, 2), dtype=np.float32),
                    None,
                    GGML_TYPE_F32,
                    None,
                ),
            ],
            "duplicate_tensor": [
                ("lora.a", a, None, GGML_TYPE_F32, 0),
                ("lora.a", a, None, GGML_TYPE_F32, 32),
                ("lora.b", b, None, GGML_TYPE_F32, 64),
            ],
            "wrong_tensor_dtype": [
                ("lora.a", a, None, GGML_TYPE_F16, None),
                ("lora.b", b, None, GGML_TYPE_F32, None),
            ],
        }
        for label, bad_tensors in tensor_cases.items():
            with self.subTest(case=label):
                raw = _build_gguf(bad_tensors)
                with self.assertRaises(ValueError):
                    gguf(raw, expected, "adapter.lora.alpha")

    def test_gguf_truncated(self):
        _, _, expected, tensors = self._sample()
        raw = _build_gguf(tensors)
        for length in (0, 3, 4, 16, 23, 60, len(raw) - 32, len(raw) - 1):
            with self.subTest(length=length), self.assertRaises(ValueError):
                gguf(raw[:length], expected, "adapter.lora.alpha")

        # Declared counts exceed serialized entries
        bad_counts = [
            _build_gguf(tensors, kv_count=10),
            _build_gguf(tensors, tensor_count=5),
        ]
        for bad in bad_counts:
            with self.assertRaises(ValueError):
                gguf(bad, expected, "adapter.lora.alpha")

    def test_gguf_alignment_overlap_and_oob_offsets(self):
        a, b, expected, _ = self._sample()
        # Unaligned offset (24 is end of lora.a, not aligned to 32)
        unaligned = _build_gguf(
            [
                ("lora.a", a, None, GGML_TYPE_F32, 0),
                ("lora.b", b, None, GGML_TYPE_F32, 24),
            ]
        )
        with self.assertRaises(ValueError):
            gguf(unaligned, expected, "adapter.lora.alpha")

        # Same aligned offset (overlap at [0, 24) and [0, 32))
        same_offset = _build_gguf(
            [
                ("lora.a", a, None, GGML_TYPE_F32, 0),
                ("lora.b", b, None, GGML_TYPE_F32, 0),
            ]
        )
        with self.assertRaises(ValueError):
            gguf(same_offset, expected, "adapter.lora.alpha")

        # Partial aligned overlap: first tensor is 64 bytes [0, 64), second starts at 32 [32, 56)
        wide = np.zeros((4, 4), dtype=np.float32)
        narrow = np.zeros((2, 3), dtype=np.float32)
        partial_overlap = _build_gguf(
            [
                ("lora.a", wide, None, GGML_TYPE_F32, 0),
                ("lora.b", narrow, None, GGML_TYPE_F32, 32),
            ]
        )
        with self.assertRaises(ValueError):
            gguf(
                partial_overlap,
                {"lora.a": wide.shape, "lora.b": narrow.shape},
                "adapter.lora.alpha",
            )

        # Offset beyond payload / huge offset
        oob = _build_gguf(
            [
                ("lora.a", a, None, GGML_TYPE_F32, 0),
                ("lora.b", b, None, GGML_TYPE_F32, 1 << 60),
            ],
            raw_data=b"\x00" * 64,
        )
        with self.assertRaises(ValueError):
            gguf(oob, expected, "adapter.lora.alpha")

    def test_gguf_nonfinite_alpha_and_tensors(self):
        a, b, expected, tensors = self._sample()
        for bad_alpha in (math.nan, math.inf, -math.inf):
            with self.subTest(alpha=bad_alpha):
                raw = _build_gguf(tensors, alpha=bad_alpha)
                with self.assertRaises(ValueError):
                    gguf(raw, expected, "adapter.lora.alpha")

        for bad_val in (np.nan, np.inf, -np.inf):
            with self.subTest(tensor_value=bad_val):
                bad_a = a.copy()
                bad_a[1, 2] = bad_val
                raw = _build_gguf(
                    [
                        ("lora.a", bad_a, None, GGML_TYPE_F32, None),
                        ("lora.b", b, None, GGML_TYPE_F32, None),
                    ]
                )
                with self.assertRaises(ValueError):
                    gguf(raw, expected, "adapter.lora.alpha")

    def test_coefficient_values(self):
        self.assertEqual(coefficient(16.0, 8, 0.5), 1.0)
        self.assertEqual(coefficient(8.0, 4, 1.0), 2.0)
        self.assertEqual(coefficient(12.0, 8, 0.25), 0.375)
        self.assertEqual(coefficient(0.0, 8, 0.5), 0.5)
        self.assertEqual(coefficient(0, 16, 1.25), 1.25)
        self.assertEqual(coefficient(16.0, 8, 0.0), 0.0)
        self.assertEqual(coefficient(16.0, 8, -0.5), -1.0)

    def test_coefficient_rejects_nonfinite_and_invalid_rank(self):
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(nonfinite=bad):
                with self.assertRaises(ValueError):
                    coefficient(bad, 8, 1.0)
                with self.assertRaises(ValueError):
                    coefficient(8.0, bad, 1.0)
                with self.assertRaises(ValueError):
                    coefficient(8.0, 8, bad)

        for bad_rank in (0, -1, -8, 1.5, False, True):
            with self.subTest(bad_rank=bad_rank):
                with self.assertRaises(ValueError):
                    coefficient(8.0, bad_rank, 1.0)
                with self.assertRaises(ValueError):
                    coefficient(0.0, bad_rank, 1.0)


if __name__ == "__main__":
    unittest.main()
