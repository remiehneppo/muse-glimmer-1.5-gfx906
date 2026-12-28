import unittest
from unittest.mock import patch

from tools.profile_layers import profile, read_bytes, stages


class LayerProfileTests(unittest.TestCase):
    def test_both_interfaces_and_request_sizes(self):
        self.assertEqual(
            read_bytes(
                {
                    "TCC_EA_RDREQ_sum": 5,
                    "TCC_EA_RDREQ_32B_sum": 2,
                    "TCC_EA1_RDREQ_sum": 4,
                    "TCC_EA1_RDREQ_32B_sum": 1,
                }
            ),
            6 * 64 + 3 * 32,
        )

    def test_fixed_graph(self):
        for mode, count in (("tg", 590), ("pp", 538)):
            ops = list(stages(mode))
            self.assertEqual(len(ops), count)
            self.assertEqual(
                [i for i, op, _ in ops if op == "attention"], list(range(52))
            )
            self.assertEqual(
                [i for i, op, _ in ops if op == "reduce"], list(range(3, 52, 4))
            )

    @patch("tools.profile_layers.read_pass", return_value=[])
    def test_missing_trace(self, _read):
        from pathlib import Path

        with self.assertRaisesRegex(ValueError, "missing samples"):
            list(profile(Path("."), 32768, "tg"))

    def test_adaptive_probes(self):
        for mode, count in (("tg", 629), ("pp", 538)):
            ops = list(stages(mode, adaptive=True))
            self.assertEqual(len(ops), count)
            self.assertEqual(
                [i for i, op, _ in ops if op == "reduce"],
                list(range(52) if mode == "tg" else range(3, 52, 4)),
            )
            attention = "wave_attention" if mode == "tg" else "prefill_attention_fa2_s"
            self.assertEqual(sum(name == attention for _, _, name in ops), 52)

    def test_trace_uses_numeric_dispatch_order(self):
        from tools.profile_layers import trace_samples

        rows = [
            {"Dispatch_Id": "10", "Kernel_Name": "muse::prefill_attention_fa2_s<T>()"},
            {"Dispatch_Id": "9", "Kernel_Name": "muse::embed_lookup_norm()"},
        ]
        ops = list(stages("pp", adaptive=True))
        schedule = [ops[0], ops[4]]
        self.assertEqual(list(trace_samples(rows, schedule, 1, "pp"))[1][2], rows[:1])
        with self.assertRaisesRegex(ValueError, "prefill_attention"):
            list(trace_samples(rows, [ops[0], list(stages("pp"))[4]], 1, "pp"))

    @patch("tools.compare_layers.read_pass")
    def test_layer_totals_include_reduction_and_outer_stages(self, read):
        from pathlib import Path

        from tools.compare_layers import summarize

        rows = []
        for trial in range(2):
            for _, _, kernel in stages("pp", adaptive=True):
                rows.append(
                    {
                        "Dispatch_Id": str(len(rows) + 1),
                        "Kernel_Name": f"muse::{kernel}()"
                        if kernel == "embed_lookup_norm"
                        else f"muse::{kernel}<T>()",
                        "Start_Timestamp": "10000",
                        "End_Timestamp": str(11000 + trial * 2000),
                        "VGPR_Count": "64",
                        "LDS_Block_Size": "32768",
                        **{
                            f"{key}_Size_{axis}": "1"
                            for key in ("Grid", "Workgroup")
                            for axis in "XYZ"
                        },
                    }
                )
        read.return_value = rows
        layers = list(summarize(Path("."), 32768, "pp", True))
        self.assertEqual(len(layers), 54)
        self.assertEqual(sum(layer["total_us"] for layer in layers), 538 * 2)
        self.assertEqual(layers[4]["reduce_us"], 2)
        self.assertEqual(layers[2]["reduce_us"], 0)
        self.assertEqual(layers[-1]["lm_head_us"], 2)
