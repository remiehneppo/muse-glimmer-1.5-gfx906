import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools.checkpoint import schema
from tools.container import open_container
from tools.convert import convert, plan, verify


class TinySource:
    def __init__(self):
        self.arrays = {"norm.weight": np.array([0x8000, 0x7FC1], "<u2")}
        for i, key in enumerate(("gate", "up", "q", "k", "v", "attn_gate")):
            self.arrays[key + ".weight_packed"] = np.full((3, 128), i * 17, "u1")
            for j, field in enumerate(("scale", "offset")):
                bits = np.arange(3, dtype="<u2") + 100 * i + 10 * j
                self.arrays[key + ".weight_" + field] = bits.reshape(3, 1).view("<f2")
        self.entries = {key: (value.shape,) for key, value in self.arrays.items()}

    def rows(self, name, start, count):
        return self.arrays[name][start : start + count]


class TestConvert(unittest.TestCase):
    def test_coverage(self):
        specs, sources = plan()
        seen = []
        for section, branches in sources.items():
            if section.endswith(".weight"):
                seen.append(section)
            else:
                fields = (
                    ("packed",) if section.endswith(".codes") else ("scale", "offset")
                )
                seen.extend(
                    b + ".weight_" + field for b in branches for field in fields
                )
        self.assertCountEqual(seen, list(schema()))
        self.assertEqual(len(specs), 629)
        self.assertEqual(
            sum(
                math.prod(shape) * (1 if kind == "U8" else 2)
                for kind, shape in specs.values()
            ),
            14364686336,
        )

    @patch("tools.convert.BLOCK", 2)
    def test_layout_and_inverse(self):
        source = TinySource()
        specs = {
            "attn.codes": ("U8", (12, 128)),
            "ffn.codes": ("U8", (6, 128)),
            "ffn.meta": ("F16", (6, 1, 2)),
            "norm.weight": ("BF16", (2,)),
        }
        sources = {
            "attn.codes": ("q", "k", "v", "attn_gate"),
            "ffn.codes": ("gate", "up"),
            "ffn.meta": ("gate", "up"),
            "norm.weight": ("norm.weight",),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.mi50"
            convert(source, path, specs, sources)
            offsets = open_container(path, specs)
            with path.open("rb") as stream:
                stream.seek(offsets["attn.codes"])
                self.assertEqual(
                    stream.read(12 * 128),
                    b"".join(bytes([v]) * 384 for v in (34, 51, 68, 85)),
                )
                stream.seek(offsets["ffn.codes"])
                self.assertEqual(
                    stream.read(6 * 128), (bytes(128) + bytes([17]) * 128) * 3
                )
                stream.seek(offsets["ffn.meta"])
                self.assertEqual(
                    np.frombuffer(stream.read(24), "<u2").tolist(),
                    [0, 10, 100, 110, 1, 11, 101, 111, 2, 12, 102, 112],
                )
                stream.seek(offsets["norm.weight"])
                self.assertEqual(stream.read(4), bytes.fromhex("0080c17f"))
            source.arrays["up.weight_offset"][-1] = 1
            with self.assertRaisesRegex(ValueError, "inverse mismatch"):
                verify(source, path, specs, sources)

    def test_convert_creates_missing_parent_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = TinySource()
            specs = {"norm.weight": ("BF16", (2,))}
            sources = {"norm.weight": ("norm.weight",)}
            out = Path(tmp) / "nested" / "dir" / "sample.mi50"
            convert(source, out, specs, sources)
            self.assertTrue(out.exists())
            offsets = open_container(out, specs)
            self.assertIn("norm.weight", offsets)
