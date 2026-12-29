import math
import unittest

import numpy as np

from tools import eval_attention_quality as eaq


class EvalAttentionQualityTests(unittest.TestCase):
    def test_distribution_metrics_identical_and_shifted(self):
        ref = np.array(
            [
                [1.0, 2.0, 3.0, 4.0, 5.0, 0.5],
                [0.2, 6.0, 1.0, 0.0, -1.0, 2.0],
            ],
            dtype=np.float32,
        )
        next_ids = np.array([4, 1], dtype=np.int64)
        same = eaq.compute_distribution_metrics(ref, ref.copy(), next_ids=next_ids)
        self.assertAlmostEqual(same["mean_kl"], 0.0, places=6)
        self.assertAlmostEqual(same["mean_cosine"], 1.0, places=6)
        self.assertEqual(same["top1_match_rate"], 1.0)
        self.assertEqual(same["top5_match_rate"], 1.0)
        self.assertAlmostEqual(same["ppl_delta_pct"], 0.0, places=6)

        cand = ref.copy()
        cand[0, 4] = 2.0
        cand[0, 3] = 5.5
        shifted = eaq.compute_distribution_metrics(ref, cand, next_ids=next_ids)
        self.assertGreater(shifted["mean_kl"], 0.0)
        self.assertAlmostEqual(shifted["top1_match_rate"], 0.5)
        self.assertEqual(shifted["top5_match_rate"], 1.0)
        self.assertTrue(math.isfinite(shifted["ppl_delta_pct"]))

    def test_first_divergence(self):
        self.assertIsNone(eaq.first_divergence([1, 2, 3], [1, 2, 3]))
        self.assertEqual(eaq.first_divergence([1, 2, 3], [1, 9, 3]), 1)
        self.assertEqual(eaq.first_divergence([1, 2], [1, 2, 3]), 2)

    def test_build_needle_prompt_exact_length_and_depths(self):
        needle = [15000, 15001, 15002, 15003]
        query = [16000, 16001]
        for depth in (0.1, 0.5, 0.9):
            prompt, pos = eaq.build_needle_prompt(200, depth, needle, query)
            self.assertEqual(len(prompt), 200)
            self.assertEqual(prompt[0], 200000)
            self.assertEqual(prompt[pos : pos + len(needle)], needle)
            self.assertEqual(prompt[-len(query) :], query)

    def test_build_needle_prompt_custom_filler_and_passkey_match(self):
        needle = [90, 91]
        query = [92, 93]
        filler = [10, 11, 12]
        prompt, pos = eaq.build_needle_prompt(25, 0.5, needle, query, filler_ids=filler)
        self.assertEqual(len(prompt), 25)
        self.assertEqual(prompt[pos : pos + 2], needle)
        self.assertEqual(prompt[1:4], filler)
        self.assertEqual(prompt[-2:], query)

        class FakeTok:
            def decode(self, ids):
                return " 739154." if ids == [1, 2] else " 000000."

        ok, dec = eaq.match_passkey_output([1, 2], [99], passkey_text="739154", tokenizer=FakeTok())
        self.assertTrue(ok)
        self.assertEqual(dec, " 739154.")
        bad, _ = eaq.match_passkey_output([3, 4], [99], passkey_text="739154", tokenizer=FakeTok())
        self.assertFalse(bad)
        syn_ok, syn_dec = eaq.match_passkey_output([5, 6, 7, 8], [6, 7])
        self.assertTrue(syn_ok)
        self.assertIsNone(syn_dec)

    def test_make_holdout_suite_lengths(self):
        suite = eaq._make_holdout_suite(tokenizer_path=None, prefix_len=4200, decode_steps=64)
        self.assertEqual(set(suite.keys()), {"vi_holdout", "en_holdout", "py_holdout"})
        for spec in suite.values():
            self.assertEqual(spec["prefix_len"], 4200)
            self.assertEqual(len(spec["ids"]), 4265)
            self.assertEqual(spec["ids"][0], 200000)

    def test_sparse_capacity_reserves_only_the_longer_tail(self):
        suite = {"real": {"ids": range(262144), "prefix_len": 262015}}
        self.assertEqual(eaq._suite_capacity(suite, 129), 262144)
        self.assertEqual(eaq._suite_capacity(suite, 130), 262145)
        self.assertEqual(eaq._suite_capacity(suite, 32), 262144)

    def test_aggregate_cannot_hide_regression(self):
        summary = {"mean_kl": 0.02, "ppl_delta_pct": 0.5, "top1_match_rate": 0.995}
        for metric, value in [("ppl_delta_pct", -2.1), ("mean_kl", 0.051),
                              ("top1_match_rate", 0.98)]:
            with self.subTest(metric=metric):
                result = eaq.evaluate_verdict(summary, {"recall_rate": 1.0},
                                              per_prompt={"py": {**summary, metric: value}})
                self.assertEqual(result["verdict"], "refuted")
                self.assertFalse(result["checks"][f"py.{metric}"])

    def test_evaluate_verdict(self):
        est = eaq.evaluate_verdict(
            {"mean_kl": 0.01, "ppl_delta_pct": 0.5},
            {"recall_rate": 1.0},
        )
        self.assertEqual(est["verdict"], "established")

        lim = eaq.evaluate_verdict({"mean_kl": 0.01, "ppl_delta_pct": 0.5}, None)
        self.assertEqual(lim["verdict"], "limited")

        ref_kl = eaq.evaluate_verdict(
            {"mean_kl": 0.12, "ppl_delta_pct": 0.5},
            {"recall_rate": 1.0},
        )
        self.assertEqual(ref_kl["verdict"], "refuted")
        self.assertFalse(ref_kl["checks"]["mean_kl_ok"])

        ref_needle = eaq.evaluate_verdict(
            {"mean_kl": 0.01, "ppl_delta_pct": 0.5},
            {"recall_rate": 0.88},
        )
        self.assertEqual(ref_needle["verdict"], "refuted")
        self.assertFalse(ref_needle["checks"]["needle_recall_ok"])


if __name__ == "__main__":
    unittest.main()
