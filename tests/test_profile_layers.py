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
