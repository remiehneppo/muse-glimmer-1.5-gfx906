import math
import unittest

import numpy as np

from tools.adapter_scores import logit_metrics


def _log_softmax(x):
    x64 = x.astype(np.float64)
    shifted = x64 - x64.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


class AdapterScoresTests(unittest.TestCase):
    def test_metrics_values_and_final_row(self):
        ref = np.array(
            [
                [2.0, 0.0, 2.0, -1.0, 0.0],
                [0.0, 3.0, 0.0, 3.0, 1.0],
                [1.0, 0.0, 0.0, 2.0, 0.0],
            ],
            dtype=np.float32,
        )
        cand = np.array(
            [
                [2.0, 2.0, 0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0, 3.0, 0.0],
                [0.0, 0.0, 4.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        ids = np.array([4, 2, 1], dtype=np.int32)

        out = logit_metrics(ref, cand, ids)
        self.assertEqual(
            set(out), {"kl", "cosine", "matches", "final_match", "nll_base", "nll"}
        )

        lp, lq = _log_softmax(ref), _log_softmax(cand)
        expected_kl = float(np.mean(np.sum(np.exp(lp) * (lp - lq), axis=1)))
        reverse_kl = float(np.mean(np.sum(np.exp(lq) * (lq - lp), axis=1)))
        expected_cos = float(
            np.mean(
                [
                    np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
                    for a, b in zip(ref.astype(np.float64), cand.astype(np.float64))
                ]
            )
        )
        expected_nll_base = float(-np.mean(lp[:-1][np.arange(2), ids[1:]]))
        expected_nll = float(-np.mean(lq[:-1][np.arange(2), ids[1:]]))

        self.assertAlmostEqual(out["kl"], expected_kl, places=6)
        self.assertNotAlmostEqual(out["kl"], reverse_kl, places=3)
        self.assertAlmostEqual(out["cosine"], expected_cos, places=6)
        self.assertEqual(out["matches"], 1)
        self.assertIs(out["final_match"], False)
        self.assertAlmostEqual(out["nll_base"], expected_nll_base, places=6)
        self.assertAlmostEqual(out["nll"], expected_nll, places=6)

        # Changing ids[0] within range does not affect next-token NLL or other metrics.
        self.assertEqual(
            logit_metrics(ref, cand, np.array([0, 2, 1], dtype=np.int32)), out
        )

        # Replacing final row changes kl, cosine, matches, final_match, not NLL.
        cand_same_final = cand.copy()
        cand_same_final[-1] = ref[-1]
        out_same_final = logit_metrics(ref, cand_same_final, ids)
        self.assertEqual(out_same_final["matches"], 2)
        self.assertIs(out_same_final["final_match"], True)
        self.assertNotAlmostEqual(out_same_final["kl"], out["kl"], places=3)
        self.assertNotAlmostEqual(out_same_final["cosine"], out["cosine"], places=3)
        self.assertAlmostEqual(out_same_final["nll_base"], out["nll_base"], places=6)
        self.assertAlmostEqual(out_same_final["nll"], out["nll"], places=6)

    def test_minimal_shape_and_identical(self):
        ref = np.array(
            [[1.0, -2.0, 0.5, 3.0, 0.0], [0.0, 1.0, 1.0, -1.0, 0.5]],
            dtype=np.float32,
        )
        ids = np.array([0, 3], dtype=np.int64)
        out = logit_metrics(ref, ref.copy(), ids)
        self.assertAlmostEqual(out["kl"], 0.0, places=6)
        self.assertAlmostEqual(out["cosine"], 1.0, places=6)
        self.assertEqual(out["matches"], 2)
        self.assertIs(out["final_match"], True)
        self.assertAlmostEqual(out["nll_base"], out["nll"], places=6)

    def test_large_logits_stability(self):
        ref = np.array(
            [[0.0, 1.0, 2.0, -1.0, 0.0], [2.0, 0.0, -2.0, 1.0, 1.0]],
            dtype=np.float32,
        )
        cand = np.array(
            [[1.0, 0.0, 2.0, 0.0, -1.0], [1.0, -1.0, 0.0, 2.0, 0.0]],
            dtype=np.float32,
        )
        ids = np.array([1, 2], dtype=np.int32)

        base = logit_metrics(ref, cand, ids)
        shifted = logit_metrics(
            (ref + 10000.0).astype(np.float32),
            (cand - 10000.0).astype(np.float32),
            ids,
        )
        for key in ("kl", "cosine", "nll_base", "nll"):
            self.assertTrue(math.isfinite(shifted[key]))
        self.assertAlmostEqual(shifted["kl"], base["kl"], places=5)
        self.assertAlmostEqual(shifted["nll_base"], base["nll_base"], places=5)
        self.assertAlmostEqual(shifted["nll"], base["nll"], places=5)
        self.assertEqual(shifted["matches"], base["matches"])
        self.assertIs(shifted["final_match"], base["final_match"])
        self.assertAlmostEqual(shifted["cosine"], -1.0, places=5)

        extreme = np.array(
            [
                [-10000.0, 0.0, 10000.0, 9999.0, -5000.0],
                [5000.0, -10000.0, 4999.0, 0.0, -10000.0],
            ],
            dtype=np.float32,
        )
        out = logit_metrics(extreme, extreme.copy(), ids)
        for key in ("kl", "cosine", "nll_base", "nll"):
            self.assertTrue(math.isfinite(out[key]))
        self.assertAlmostEqual(out["kl"], 0.0, places=6)
        self.assertAlmostEqual(out["cosine"], 1.0, places=6)

    def test_validation_errors(self):
        ref = np.array(
            [[1.0, 2.0, 3.0, 4.0, 5.0], [5.0, 4.0, 3.0, 2.0, 1.0]],
            dtype=np.float32,
        )
        cand = ref.copy()
        ids = np.array([0, 4], dtype=np.int32)

        bad_shapes = [
            (ref, np.zeros((2, 6), dtype=np.float32), ids),
            (ref, np.zeros((3, 5), dtype=np.float32), ids),
            (ref[0], cand[0], ids),
            (ref[None, ...], cand[None, ...], ids),
            (ref[:1], cand[:1], ids[:1]),
            (ref[:, :4], cand[:, :4], np.array([0, 3], dtype=np.int32)),
        ]
        for r, c, t in bad_shapes:
            with self.assertRaises(ValueError):
                logit_metrics(r, c, t)

        for value in (np.nan, np.inf, -np.inf):
            bad_ref = ref.copy()
            bad_ref[-1, 0] = value
            with self.assertRaises(ValueError):
                logit_metrics(bad_ref, cand, ids)
            bad_cand = cand.copy()
            bad_cand[0, 2] = value
            with self.assertRaises(ValueError):
                logit_metrics(ref, bad_cand, ids)

        zero_ref = ref.copy()
        zero_ref[-1] = 0.0
        with self.assertRaises(ValueError):
            logit_metrics(zero_ref, cand, ids)
        zero_cand = cand.copy()
        zero_cand[0] = 0.0
        with self.assertRaises(ValueError):
            logit_metrics(ref, zero_cand, ids)

        bad_ids = [
            np.array([-1, 0], dtype=np.int32),
            np.array([0, 5], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([0, 1, 2], dtype=np.int32),
            np.array([[0, 1]], dtype=np.int32),
            np.array([0.5, 1.0], dtype=np.float32),
        ]
        for t in bad_ids:
            with self.assertRaises(ValueError):
                logit_metrics(ref, cand, t)
