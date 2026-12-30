import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.trace import compare

VOCAB = 202048


def _nll(logits, targets):
    x = logits.astype(np.float64)
    return np.logaddexp.reduce(x, axis=1) - x[np.arange(len(targets)), targets]


def _write_fixture(
    folder,
    ids,
    logits,
    *,
    source="meta/model",
    revision="a40eef9",
    mode="meta",
    points=None,
    extra=None,
):
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {"ids": ids, "source": source, "revision": revision, "mode": mode}
    if points:
        arrays.update(points)
    if extra:
        arrays.update(extra)
    np.savez(folder / "blocks.npz", **arrays)
    for start in range(0, len(ids), 16):
        chunk = logits[start : start + 16]
        count = max(0, min(len(chunk), len(ids) - start - 1))
        loss = (
            _nll(chunk[:count], ids[start + 1 : start + 1 + count])
            if count
            else np.empty(0)
        )
        np.savez(folder / f"head-{start // 16}.npz", logits=chunk, nll=loss)


def _expected_metrics(a, b):
    x = a.astype(np.float64).ravel()
    y = b.astype(np.float64).ravel()
    return {
        "rel_l2": float(np.linalg.norm(y - x) / np.linalg.norm(x)),
        "cosine": float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))),
        "max_abs": float(np.max(np.abs(y - x))),
    }


class TraceTests(unittest.TestCase):
    def test_dump_revision_must_match_fixture_and_pin(self):
        from tools.checkpoint import REVISION
        from tools.verify_gpu_trace import validate_dump_revision

        for dumped, fixture in [("other", REVISION), (REVISION, "other"), ("old", "old"),
                                (None, REVISION)]:
            with self.assertRaisesRegex(ValueError, "revision"):
                validate_dump_revision({"revision": dumped}, fixture)
        self.assertEqual(validate_dump_revision({"revision": REVISION}, REVISION), REVISION)

    def test_fixture_kv_mode_validation(self):
        from tools.verify_gpu_trace import validate_fixture_kv_mode

        validate_fixture_kv_mode('grouped-a8-swaBF16-globalQ4', 'grouped', 'q4')
        with self.assertRaises(ValueError):
            validate_fixture_kv_mode('grouped-a8-swaBF16-globalQ4', 'grouped', 'fp16')
        validate_fixture_kv_mode('grouped-kv-fp16', 'grouped', 'fp16')
        with self.assertRaises(ValueError):
            validate_fixture_kv_mode('grouped-kv-fp16', 'grouped', 'q4')
        validate_fixture_kv_mode('grouped-kv-q4', 'grouped', 'q4')
        with self.assertRaises(ValueError):
            validate_fixture_kv_mode('grouped-kv-q4', 'grouped', 'fp16')

    def test_dump_length_must_match_fixture_ids(self):
        from tools.verify_gpu_trace import validate_dump_length

        self.assertEqual(validate_dump_length({'m': 5}, 5), 5)
        with self.assertRaisesRegex(ValueError, 'token count mismatch'):
            validate_dump_length({'m': 4}, 5)

    def _base_data(self):
        rng = np.random.default_rng(0)
        ids = np.arange(17, dtype=np.int32)
        logits_a = rng.standard_normal((17, VOCAB), dtype=np.float32) * 0.05
        logits_b = logits_a.copy()
        # Perturb only the very last position (head-1.npz), excluded from score().
        logits_b[16, 5] += 2.0
        pts_a = {
            "blk.10.resid": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
            "blk.2.ffn": np.array([2.0, -1.0, 0.5], dtype=np.float32),
            "blk.0.attn": np.array([1.0, 0.0, -1.0], dtype=np.float32),
            "final_norm": np.array([3.0, 4.0], dtype=np.float32),
        }
        pts_b = {
            "blk.10.resid": np.array([[1.0, 2.5], [3.0, 3.5]], dtype=np.float32),
            "blk.2.ffn": np.array([2.2, -1.0, 0.25], dtype=np.float32),
            "blk.0.attn": np.array([1.0, 0.0, -1.0], dtype=np.float32),
            "final_norm": np.array([3.0, 5.0], dtype=np.float32),
        }
        return ids, logits_a, logits_b, pts_a, pts_b

    def test_compare_points_and_last_position_logits(self):
        ids, logits_a, logits_b, pts_a, pts_b = self._base_data()
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "ref", Path(tmp) / "cand"
            _write_fixture(
                a, ids, logits_a, mode="meta", points=pts_a, extra={"meta_tag": "v1"}
            )
            _write_fixture(
                b, ids, logits_b, mode="group", points=pts_b, extra={"meta_tag": "v1"}
            )

            result = compare(a, b)
            self.assertEqual(result["targets"], 16)
            self.assertEqual(result["revision"], "a40eef9")
            self.assertEqual(
                result["baseline"], {"source": "meta/model", "mode": "meta"}
            )
            self.assertEqual(
                result["candidate"], {"source": "meta/model", "mode": "group"}
            )
            # score() excludes position 16, so score-side metrics are exact matches.
            self.assertAlmostEqual(result["cosine"], 1.0, places=12)
            self.assertAlmostEqual(result["relative_ppl_change"], 0.0, places=12)
            # Per-point order is numeric by block index, then final_norm.
            self.assertEqual(
                list(result["points"].keys()),
                ["blk.0.attn", "blk.2.ffn", "blk.10.resid", "final_norm"],
            )
            for name in pts_a:
                exp = _expected_metrics(pts_a[name], pts_b[name])
                for metric, value in exp.items():
                    self.assertAlmostEqual(
                        result["points"][name][metric], value, places=12
                    )
            # Final logits include position 16 across all shards.
            exp_logits = _expected_metrics(logits_a, logits_b)
            self.assertAlmostEqual(result["logits"]["max_abs"], 2.0, places=6)
            self.assertGreater(result["logits"]["rel_l2"], 0.0)
            self.assertLess(result["logits"]["cosine"], 1.0)
            for metric, value in exp_logits.items():
                self.assertAlmostEqual(result["logits"][metric], value, places=12)

            proc = subprocess.run(
                [sys.executable, "-m", "tools.trace", str(a), str(b)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(json.loads(proc.stdout), result)

    def test_validation_errors(self):
        ids, logits_a, _, pts_a, _ = self._base_data()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root / "ref"
            _write_fixture(ref, ids, logits_a, mode="meta", points=pts_a)

            cases = [
                (
                    "keys",
                    {"points": {k: v for k, v in pts_a.items() if k != "final_norm"}},
                    "mismatched blocks.npz keys",
                ),
                (
                    "revision_diff",
                    {"revision": "deadbeef", "points": pts_a},
                    "different revision",
                ),
                (
                    "revision_empty",
                    {"revision": "  ", "points": pts_a},
                    "missing revision",
                ),
                (
                    "source_diff",
                    {"source": "other/model", "points": pts_a},
                    "different source",
                ),
                (
                    "shape",
                    {"points": {**pts_a, "blk.0.attn": np.ones(4, dtype=np.float32)}},
                    "shape mismatch",
                ),
                ("ids", {"ids": ids + 1, "points": pts_a}, "different token sequences"),
                (
                    "nan_point",
                    {
                        "points": {
                            **pts_a,
                            "blk.2.ffn": np.array([np.nan, 0.0, 0.0], dtype=np.float32),
                        }
                    },
                    "non-finite",
                ),
                (
                    "inf_norm",
                    {
                        "points": {
                            **pts_a,
                            "final_norm": np.array([np.inf, 1.0], dtype=np.float32),
                        }
                    },
                    "non-finite",
                ),
                (
                    "non_numeric",
                    {"points": {**pts_a, "final_norm": np.array(["a", "b"])}},
                    "invalid numeric",
                ),
            ]
            for name, kwargs, pattern in cases:
                cand = root / name
                local_ids = kwargs.pop("ids", ids)
                _write_fixture(cand, local_ids, logits_a, mode="group", **kwargs)
                with (
                    self.subTest(case=name),
                    self.assertRaisesRegex(ValueError, pattern),
                ):
                    compare(ref, cand)

            zero = root / "zero"
            _write_fixture(
                zero, ids, logits_a, points={**pts_a, "final_norm": np.zeros(2, "f4")}
            )
            metric = compare(zero, ref)["points"]["final_norm"]
            self.assertEqual(metric, {"rel_l2": None, "cosine": None, "max_abs": 4.0})

            missing_rev = root / "missing_rev"
            missing_rev.mkdir()
            np.savez(
                missing_rev / "blocks.npz",
                ids=ids,
                source="meta/model",
                mode="meta",
                **pts_a,
            )
            with (
                self.subTest(case="missing_rev"),
                self.assertRaisesRegex(ValueError, "mismatched blocks.npz keys"),
            ):
                compare(ref, missing_rev)

            both_missing_rev = root / "both_missing_rev"
            both_missing_rev.mkdir()
            np.savez(
                both_missing_rev / "blocks.npz",
                ids=ids,
                source="meta/model",
                mode="meta",
                **pts_a,
            )
            with (
                self.subTest(case="both_missing_rev"),
                self.assertRaisesRegex(ValueError, "missing revision"),
            ):
                compare(missing_rev, both_missing_rev)

            extra_shard = root / "extra_shard"
            _write_fixture(extra_shard, ids, logits_a, mode="group", points=pts_a)
            np.savez(
                extra_shard / "head-2.npz",
                logits=np.zeros((1, VOCAB), dtype=np.float32),
                nll=np.empty(0),
            )
            with (
                self.subTest(case="extra_shard"),
                self.assertRaisesRegex(
                    ValueError, "unexpected or missing logit shards"
                ),
            ):
                compare(ref, extra_shard)

            bad_shard_key = root / "bad_shard_key"
            _write_fixture(bad_shard_key, ids, logits_a, mode="group", points=pts_a)
            with np.load(bad_shard_key / "head-1.npz") as f:
                np.savez(
                    bad_shard_key / "head-1.npz",
                    logits=f["logits"],
                    nll=f["nll"],
                    extra=np.array([1.0]),
                )
            with (
                self.subTest(case="bad_shard_key"),
                self.assertRaisesRegex(ValueError, "mismatched keys in head-1.npz"),
            ):
                compare(ref, bad_shard_key)

            nan_last_logit = root / "nan_last_logit"
            bad_logits = logits_a.copy()
            bad_logits[16, 0] = np.nan
            _write_fixture(nan_last_logit, ids, bad_logits, mode="group", points=pts_a)
            with (
                self.subTest(case="nan_last_logit"),
                self.assertRaisesRegex(ValueError, "invalid logits|non-finite"),
            ):
                compare(ref, nan_last_logit)
