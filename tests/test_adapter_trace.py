import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools.adapter_scores import aggregate, check_activation, compare, validate_run
from tools.adapter_trace import TraceGraph, verify_original
from tools.adapters import PINS
from tools.checkpoint import REVISION
from tools.quant import activation
from tools.reference import BASE, fixture
from tools.rows import VOCAB


class AdapterTraceTests(unittest.TestCase):
    def test_a8_before_delta(self):
        x = np.arange(256, dtype="f4")[None]
        graph = TraceGraph(None, "meta")
        with patch("tools.adapters.AdapterGraph.linear", return_value=x):
            for op, name in (("self_attn", "o_proj"), ("mlp", "down_proj")):
                graph.linear(f"{BASE}layers.3.{op}.{name}", x)
                graph.linear(f"{BASE}layers.4.{op}.{name}", x)
        self.assertEqual(len(graph.trace), 4)
        arrays = {**graph.trace, "blk.3.gated": x, "blk.3.swiglu": x}
        check_activation(arrays, 3)
        arrays["blk.3.down_proj.a8"][0, 0] += 1
        with self.assertRaisesRegex(ValueError, "down_proj"):
            check_activation(arrays, 3)
        arrays["blk.3.down_proj.a8"] = activation(x)[0]
        arrays["blk.3.o_proj.sx"] *= 2
        with self.assertRaisesRegex(ValueError, "o_proj"):
            check_activation(arrays, 3)

    def test_final_logits_checked_even_without_next_id(self):
        ids = np.array([3, 4], dtype="i4")
        logits = np.ones((2, VOCAB), dtype="f4")
        trace = {"final_norm": np.ones((2, 4), dtype="f4")}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fixture(folder, ids, "meta", trace, logits)
            verify_original(folder, ids, trace, logits)
            logits[-1, -1] = 2
            with self.assertRaisesRegex(ValueError, "logits"):
                verify_original(folder, ids, trace, logits)

    def test_mixed_sources_or_missing_controls(self):
        info = {
            "pins": PINS,
            "revision": REVISION,
            "strength": 0.75,
            "controls": ["zero", "off"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for key, value in (
                ("pins", {}),
                ("controls", ["off"]),
                ("revision", "changed"),
                ("strength", 0),
                ("strength", True),
            ):
                (folder / "run.json").write_text(json.dumps({**info, key: value}))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    validate_run(folder, "meta")

    def test_comparison_catches_signed_zero(self):
        ids = np.array([1, 0])
        logits = np.ones((2, 5), "f4")
        a = (ids, {"final_norm": np.array([0.0])}, logits)
        b = (ids, {"final_norm": np.array([-0.0])}, logits)
        with self.assertRaisesRegex(ValueError, "final_norm"):
            compare(a, b, True)
        self.assertIsNone(compare(a, b)["rel_l2"]["final_norm"])
        with self.assertRaisesRegex(ValueError, "ids"):
            compare(a, (ids[::-1], a[1], logits))

    def test_aggregate_weights_labels_and_positions_separately(self):
        rows = [
            {
                "tokens": n,
                "kl": v,
                "nll_base": 0,
                "nll": v,
                "changed": {"down_proj.a8": 1},
                "cosine": 1,
                "matches": n - 1,
                "final_match": True,
            }
            for n, v in [(2, 1), (4, 3)]
        ]
        result = aggregate(rows)
        self.assertAlmostEqual(result["ppl"], math.exp(2.5))
        self.assertAlmostEqual(result["mean_kl"], 14 / 6)
        self.assertEqual(result["targets"], 4)
        self.assertEqual(result["positions"], 6)
        self.assertEqual(result["changed"]["down_proj.a8"], 2)


class DeltaTests(unittest.TestCase):
    def test_a8_rounding_does_not_replace_fp32_input(self):
        from tools.adapter_scores import delta_sensitivity
        from tools.adapters import Adapter

        x = np.zeros((1, 256), "f4")
        x[0, :2] = [127, 0.25]
        row = np.zeros_like(x)
        row[0, 1] = 1
        arrays = {}
        pairs = {}
        for module, op, point in (
            ("self_attn", "o_proj", "gated"),
            ("mlp", "down_proj", "swiglu"),
        ):
            key = f"blk.0.{op}"
            arrays["blk.0." + point] = x.copy()
            arrays[key + ".a8"], arrays[key + ".sx"] = activation(x)
            pairs[f"{BASE}layers.0.{module}.{op}"] = (row, np.ones((2, 1), "f4"))
        adapter = Adapter("test", 1, 1.0, pairs)
        with patch("tools.adapter_scores.TRACE", (0,)):
            result = delta_sensitivity(arrays, adapter, 0.75)
            self.assertEqual(result, {"o_proj": 1.0, "down_proj": 1.0})
            row.fill(0)
            self.assertEqual(
                delta_sensitivity(arrays, adapter, 0.75),
                {"o_proj": None, "down_proj": None},
            )
        np.testing.assert_array_equal(arrays["blk.0.gated"], x)

    def test_axes_are_not_interchanged(self):
        from tools.adapter_scores import MODES, report

        roots = [Path(k) for k in MODES]

        def trace(path, mode, tag):
            ids = np.array([1, 2])
            offsets = {"meta": 0, "bf16_lut": 0, "grouped": 1}
            pred = offsets[mode] + (2 if tag != "off" else 0)
            x = np.eye(5, dtype="f4")[[pred, pred]]
            return ids, {"final_norm": x}, x

        with (
            patch("tools.adapter_scores.TASKS", ("vi",)),
            patch("tools.adapter_scores.validate_run", return_value=0.75),
            patch("tools.adapter_scores.load"),
            patch("tools.adapter_scores.delta_sensitivity", return_value={}),
            patch("tools.adapter_scores.read_trace", side_effect=trace),
            patch("tools.adapter_scores.verify_original"),
        ):
            data = report(roots, Path("fixtures"), Path("adapters"))
        row = data["tasks"]["grouped/meepen"]["vi"]
        self.assertEqual(row["kernel"]["last_top1"], [2, 3])
        self.assertEqual(row["adapter"]["last_top1"], [1, 3])
        self.assertEqual(row["total"]["last_top1"], [0, 3])
