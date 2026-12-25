import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools.audit_artifact import Artifact, audit, layout, restore
from tools.audit_math import isolate
from tools.container import write
from tools.convert import convert, plan
from tools.replay import exact


class Audit(unittest.TestCase):
    def test_schema_and_lanes(self):
        self.assertEqual(layout(), plan()[0])
        expected = np.array([[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]], "u1")
        native = np.array([[0x40, 0x51, 0x62, 0x73, 0xC8, 0xD9, 0xEA, 0xFB]], "u1")
        np.testing.assert_array_equal(restore(native), expected)

    def test_detects_semantic_errors_with_valid_checksums(self):
        # A producer can write the wrong rows and still compute consistent checksums.
        root = "model.language_model.layers.0."
        att = root + "self_attn."
        mlp = root + "mlp."
        ref = {}
        for key, value in (("q", 1), ("k", 2), ("v", 3), ("gate", 4)):
            ref[att + key + "_proj.weight_packed"] = np.full((1, 128), value * 17, "u1")
        ref[mlp + "gate_proj.weight_scale"] = np.array([[1], [3]], "f2")
        ref[mlp + "up_proj.weight_scale"] = np.array([[2], [4]], "f2")
        ref[mlp + "up_proj.weight_offset"] = np.array([[-2], [-4]], "f2")
        ref[root + "input_layernorm.weight"] = np.array([0x8000, 0], "u2")
        schema = {
            key: (
                {np.dtype("u1"): "U8", np.dtype("f2"): "F16", np.dtype("u2"): "BF16"}[
                    x.dtype
                ],
                list(x.shape),
            )
            for key, x in ref.items()
        }

        class Source:
            @staticmethod
            def rows(key, start, n):
                return ref[key][start : start + n]

        codes = np.zeros((8704, 128), "u1")
        for i, start in enumerate((0, 4096, 4352, 4608), 1):
            codes[start] = i * 17
        meta = np.zeros((39936, 1, 2), "f2")
        meta[:4, 0, :] = [[1, -1], [2, -2], [3, -3], [4, -4]]
        tensors = {
            att + "qkvg.codes": codes,
            mlp + "gate_up.meta": meta,
            root + "input_layernorm.weight": ref[root + "input_layernorm.weight"],
        }
        specs = {
            k: (
                schema[root + "input_layernorm.weight"][0]
                if k.endswith(".weight")
                else ("U8" if k.endswith(".codes") else "F16"),
                v.shape,
            )
            for k, v in tensors.items()
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("tools.audit_artifact.schema", return_value=schema),
            patch("tools.audit_artifact.layout", return_value=specs),
        ):
            for problem in (None, "kv", "paired", "metadata", "nibble"):
                data = {k: v.copy() for k, v in tensors.items()}
                c = data[att + "qkvg.codes"]
                m = data[mlp + "gate_up.meta"]
                if problem == "kv":
                    c[[4096, 4352]] = c[[4352, 4096]]
                elif problem == "paired":
                    m[[0, 1]] = m[[1, 0]]
                elif problem == "metadata":
                    m[:] = m[..., ::-1].copy()
                elif problem == "nibble":
                    c[0, 0] ^= 0x10
                path = Path(tmp) / f"{problem}.mi50"
                write(path, specs, lambda name, data=data: [data[name].tobytes()])
                reader = Artifact(path)
                if problem:
                    with self.assertRaisesRegex(ValueError, "mismatch"):
                        audit(Source(), reader)
                else:
                    self.assertEqual(
                        audit(Source(), reader), {"U8": 512, "F16": 12, "BF16": 4}
                    )

    def test_bad_output_never_published(self):
        name = "model.language_model.norm.weight"
        schema = {name: ("BF16", [2])}
        specs = {name: ("BF16", (2,))}

        class Source:
            entries = schema

            @staticmethod
            def rows(key, start, n):
                return np.array([0x3F80, 0x4000], "u2")[start : start + n]

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("tools.audit_artifact.schema", return_value=schema),
            patch("tools.convert.plan", return_value=(specs, {name: (name,)})),
        ):
            path = Path(tmp) / "test.mi50"
            with (
                patch("tools.convert.chunks", return_value=[bytes(4)]),
                self.assertRaisesRegex(ValueError, "mismatch"),
            ):
                convert(Source(), path)
            self.assertFalse(path.exists())
            convert(Source(), path)
            self.assertTrue(path.is_file())

    def test_isolates_bf16(self):
        rng = np.random.default_rng(906)
        x = rng.normal(size=(3, 512)).astype("f4")
        packed = rng.integers(256, size=(5, 256), dtype="u1")
        offset = np.full((5, 2), -7.5, "f2")
        for scale in (1.0, 0.0123):
            m = isolate((packed, np.full((5, 2), scale, "f2"), offset), x, None)
            self.assertLess(m["residual_after_bf16"], 1e-5)
            if scale == 1:
                self.assertEqual(m["bf16_vs_fp32"], 0)
            else:
                self.assertGreater(m["bf16_vs_fp32"], 1e-4)
        with self.assertRaisesRegex(ValueError, "byte mismatch"):
            exact("norm", np.array([0.0]), np.array([-0.0]))
