import unittest

from tools import bench_baselines as bb


class BenchBaselinesTests(unittest.TestCase):
    def test_compute_dflash_summary(self):
        row = {
            "standalone": {"decode_tok_s": 44.0},
            "dflash_16": {
                "decode_tok_s": 88.0,
                "accept_rate": 0.6,
                "greedy_exact_match": True,
                "draft_fwd_ms": 200.0,
                "draft_head_ms": 80.0,
                "target_verify_ms": 1000.0,
            },
            "dflash_8": {
                "decode_tok_s": 40.0,
                "accept_rate": 0.25,
                "greedy_exact_match": True,
                "draft_fwd_ms": 150.0,
                "draft_head_ms": 60.0,
                "target_verify_ms": 900.0,
            },
            "dflash_adaptive": {
                "decode_tok_s": 46.0,
                "accept_rate": 0.42,
                "greedy_exact_match": True,
                "draft_fwd_ms": 120.0,
                "draft_head_ms": 48.0,
                "target_verify_ms": 800.0,
            },
        }
        summary = bb.compute_dflash_summary(row)
        self.assertAlmostEqual(summary["dflash_16"]["speedup"], 2.0)
        self.assertAlmostEqual(summary["dflash_8"]["speedup"], 0.9091, places=4)
        self.assertAlmostEqual(summary["dflash_adaptive"]["speedup"], 1.0455, places=4)
        self.assertTrue(summary["dflash_16"]["greedy_exact_match"])
        self.assertTrue(summary["dflash_adaptive"]["greedy_exact_match"])

    def test_compute_lora_summary(self):
        row = {
            "runs": [
                {"adapter": "off", "rank": 0, "decode_tok_s": 40.0, "adapter_vram_mib": 0.0},
                {"adapter": "meepen", "rank": 8, "decode_tok_s": 32.0, "adapter_vram_mib": 59.3},
            ]
        }
        summary = bb.compute_lora_summary(row)
        self.assertAlmostEqual(summary["off_tok_s"], 40.0)
        meep = summary["adapters"]["meepen"]
        self.assertAlmostEqual(meep["overhead_ms"], 6.25, places=2)
        self.assertAlmostEqual(meep["overhead_pct"], 25.0, places=2)

    def test_compute_lora_summary_missing_off(self):
        with self.assertRaises(ValueError):
            bb.compute_lora_summary({"runs": [{"adapter": "meepen", "decode_tok_s": 30.0}]})


if __name__ == "__main__":
    unittest.main()
