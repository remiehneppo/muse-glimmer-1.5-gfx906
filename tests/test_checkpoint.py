import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.checkpoint import PIN, SHARDS, Checkpoint, header, schema, verify


class TestCheckpoint(unittest.TestCase):
    def test_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            expected = {"size": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
            with patch.dict(PIN["files"], dict.fromkeys(SHARDS, expected)):
                for name in SHARDS:
                    (root / name).write_bytes(b"abc")
                verify(root, SHARDS)
                for name in SHARDS:
                    path = root / name
                    path.unlink()
                    with self.assertRaises(FileNotFoundError):
                        verify(root, SHARDS)
                    for bad in (b"ab", b"abd", b"abcx"):
                        path.write_bytes(bad)
                        with self.assertRaises(ValueError):
                            verify(root, SHARDS)
                    path.write_bytes(b"abc")

    def test_mixed_revision(self):
        names = (*SHARDS, "chat_template.jinja")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pins = {}
            for i, name in enumerate(names):
                data = bytes([i, 0])
                (root / name).write_bytes(data)
                pins[name] = {
                    "size": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            with patch.dict(PIN["files"], pins):
                verify(root, names)
                for i, name in enumerate(names):
                    (root / name).write_bytes(bytes([i, 1]))
                    with self.assertRaisesRegex(ValueError, "revision"):
                        verify(root, names)
                    (root / name).write_bytes(bytes([i, 0]))

    def test_schema(self):
        entries = schema()
        self.assertEqual(len(entries), 1463)
        self.assertEqual(sum(d == "BF16" for d, _ in entries.values()), 209)
        self.assertEqual(sum(d == "U8" for d, _ in entries.values()), 418)

    def test_rows_and_invalid_headers(self):
        expected = {"w": ("U8", [2, 2]), "s": ("F16", [1])}
        w = {"dtype": "U8", "shape": [2, 2], "data_offsets": [0, 4]}
        s = {"dtype": "F16", "shape": [1], "data_offsets": [4, 6]}

        def pack(obj):
            raw = json.dumps(obj).encode() if isinstance(obj, dict) else obj
            return len(raw).to_bytes(8, "little") + raw + b"abcdef"

        payload = pack({"w": w, "s": s})
        entries = header(io.BytesIO(payload), len(payload), expected)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample"
            path.write_bytes(payload)
            reader = object.__new__(Checkpoint)
            reader.entries = {key: (path, *entry) for key, entry in entries.items()}
            self.assertEqual(reader.rows("w", 0, 1).tobytes(), b"ab")
            self.assertEqual(reader.rows("w", 1, 1).tobytes(), b"cd")
            self.assertEqual(reader.rows("s", 0, 1).tobytes(), b"ef")
            for start, count in ((-1, 1), (1, 2), (2, 1), (0, 0)):
                with self.assertRaises(ValueError):
                    reader.rows("w", start, count)
        for obj in (
            b"[]",
            {"w": None, "s": s},
            {"w": {}, "s": s},
            {"w": w},
            {"w": w, "s": s, "x": s},
            b'{"w":{},"w":{}}',
            {"w": dict(w, dtype="I8"), "s": s},
            {"w": dict(w, shape=[4]), "s": s},
            *(
                {"w": w, "s": dict(s, data_offsets=[a, a + 2])}
                for a in (3, 5, -1, 2**64)
            ),
        ):
            bad = pack(obj)
            with self.assertRaises(ValueError):
                header(io.BytesIO(bad), len(bad), expected)
        with self.assertRaises(ValueError):
            header(io.BytesIO(payload), len(payload) - 1, expected)
