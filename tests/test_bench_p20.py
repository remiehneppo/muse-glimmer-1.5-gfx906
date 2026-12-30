import unittest

from tools.bench_p20 import summarize


class SamplingBenchmark(unittest.TestCase):
    def test_paired_runs(self):
        runs = [
            {
                "arm": mode,
                "seed": seed,
                "block_cycles": {"4": 2},
                "spec_sampling_mode": mode,
                "spec_fallback_reason": "",
                "ttft_ms": 10,
                "digest": str(seed),
                "decode_tok_s": 10 if mode == "off" else 12,
            }
            for seed in range(5)
            for mode in ("off", "greedy", "greedy", "off")
        ]
        result = summarize(runs, "greedy")
        self.assertAlmostEqual(result["spec_speedup"], 1.2)
        self.assertEqual(result["pairs"], 10)
        with self.assertRaises(ValueError):
            summarize(runs[:-4], "greedy")
        for bad in (
            {"block_cycles": {"4": 0}},
            {"spec_sampling_mode": "probabilistic"},
            {"spec_fallback_reason": "target"},
        ):
            with self.assertRaisesRegex(ValueError, "verify"):
                summarize([runs[0], runs[1] | bad, *runs[2:]], "greedy")
        auto = [
            row
            if row["arm"] == "off"
            else row
            | {
                "arm": "auto",
                "block_cycles": {},
                "spec_sampling_mode": "off",
                "spec_fallback_reason": "cooldown",
            }
            for row in runs
        ]
        self.assertEqual(summarize(auto, "auto")["target_only_runs"], 10)
        runs[1]["digest"] = "different"
        with self.assertRaisesRegex(ValueError, "parity"):
            summarize(runs, "greedy")
