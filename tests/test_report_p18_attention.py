import unittest

from tools.report_p18_attention import profile, schedule, validate_layouts


class AttentionReportTest(unittest.TestCase):
    def test_split_cost_only_counts_global_layers(self):
        sample = [
            {
                "Kernel_Name": "muse::" + name + "<KvQ4Group>",
                "Grid_Size_Z": 16,
                "Start_Timestamp": 0,
                "End_Timestamp": 2000 if name == "attention_splitk_reduce" else 1000,
                "Scratch_Size": 0,
                "VGPR_Count": 63,
                "LDS_Block_Size": 32768,
            }
            for _, name in schedule("pp")
        ]
        result = profile([sample, sample], 16)
        self.assertEqual(result["q4_ms"], 0.013)
        self.assertEqual(result["reduce_ms"], 0.026)
        with self.assertRaises(ValueError):
            profile([sample], 64)

    def test_layout_grid(self):
        rows = [
            {
                "pos": pos,
                "m": m,
                "splits": splits,
                "variant": name,
                "rel_l2": 0,
                "local_mem": 0,
                "lds": 32768,
                "gpu_p50_us": 1,
                "gpu_p95_us": 2,
            }
            for pos, m, splits in (
                (32768, 129, 17),
                (32256, 512, 16),
                (130560, 512, 64),
            )
            for name in ("fa2_t4_k64_unroll1", "baseline", "xor_k", "xor_v", "xor_kv")
        ]
        validate_layouts(rows)
        for bad in (
            rows[1:],
            rows + rows[:1],
            [{**rows[0], "rel_l2": 1e-8}, *rows[1:]],
            [{**rows[0], "local_mem": 4}, *rows[1:]],
        ):
            with self.assertRaises(ValueError):
                validate_layouts(bad)
