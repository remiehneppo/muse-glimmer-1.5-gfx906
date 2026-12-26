import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools.adapters import EMBED, PINS, Adapter, AdapterGraph, load, peft
from tools.reference import Graph


class AdapterTests(unittest.TestCase):
    def test_wrong_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "AtomicChat"
            folder.mkdir()
            filename, spec = next(iter(PINS["AtomicChat"]["files"].items()))
            with (folder / filename).open("wb") as f:
                f.truncate(spec["bytes"])
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load(tmp, "AtomicChat")

    def test_peft(self):
        cfg = {
            "base_model_name_or_path": "meta-models/Muse-Glimmer-1.5-30B",
            "peft_type": "LORA",
            "r": 8,
            "lora_alpha": 8,
            "bias": "none",
            "use_dora": False,
            "use_rslora": False,
            "fan_in_fan_out": False,
            "target_modules": ["o_proj", "down_proj"],
            "rank_pattern": {},
            "alpha_pattern": {},
        }

        def read(config, key="a", dtype="F32", value=1):
            raw = json.dumps(
                {key: {"dtype": dtype, "shape": [1, 1], "data_offsets": [0, 4]}}
            ).encode()
            return peft(
                len(raw).to_bytes(8, "little") + raw + np.float32(value).tobytes(),
                json.dumps(config),
                {"a": (1, 1)},
            )

        arrays, alpha = read(cfg)
        self.assertEqual(alpha, 8)
        self.assertEqual(arrays["a"].item(), 1)
        for kwargs in (
            {"key": "unexpected.layer"},
            {"dtype": "F16"},
            {"value": np.nan},
        ):
            with self.assertRaises(ValueError):
                read(cfg, **kwargs)
        for key in (
            "r",
            "lora_alpha",
            "use_rslora",
            "target_modules",
            "base_model_name_or_path",
        ):
            with self.assertRaises(ValueError):
                read({**cfg, key: None})

    def test_projection_switch_and_embedding(self):
        a = np.array([[2, 3]], "f4")
        b = np.array([[1], [2]], "f4")
        table = np.array([[2], [3], [5]], "f4")
        adapter = Adapter("test", 1, 1.0, {"o_proj": (a, b), EMBED: (table, b)})
        graph = AdapterGraph(None, "grouped")
        x = np.array([[0.001, 1]], "f4")
        graph.select(adapter, 0.5)
        with patch.object(Graph, "linear", side_effect=lambda *_: np.zeros_like(x)):
            np.testing.assert_allclose(
                graph.linear("o_proj", x), [[1.501, 3.002]], rtol=1e-6
            )
            np.testing.assert_array_equal(graph.linear("lm_head", x), 0)
        ids = np.array([2, 0, 2])
        with patch.object(
            Graph, "embedding", side_effect=lambda *_: np.zeros((3, 2), "f4")
        ):
            np.testing.assert_array_equal(
                graph.embedding(ids), [[2.5, 5], [1, 2], [2.5, 5]]
            )
            for bad in ([-1], [3], [1.5], []):
                with self.assertRaises(ValueError):
                    graph.embedding(bad)
            graph.trace["old"] = True
            graph.select(adapter, 0)
            self.assertFalse(graph.trace)
            np.testing.assert_array_equal(graph.embedding(ids), 0)
            graph.select(None)
            np.testing.assert_array_equal(graph.embedding(ids), 0)
