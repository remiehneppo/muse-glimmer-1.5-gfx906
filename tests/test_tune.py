import random
import unittest

from tools.tune import rank

META = "gemv.meta.v1"
GROUPED = "gemv.grouped.v1"
LUT = "gemv.bf16_lut.v1"


def make_rows(kernel_id, p50s, *, p95s=None, **overrides):
    p95s = p50s if p95s is None else p95s
    base = {
        "kernel_id": kernel_id,
        "correct": True,
        "meta_exact": True,
        "rel_l2": 1e-6,
        "meta_rel_l2": 1e-6,
    }
    base.update(overrides)
    return [
        {**base, "trial": t, "gpu_p50_us": p50, "gpu_p95_us": p95}
        for t, (p50, p95) in enumerate(zip(p50s, p95s, strict=True))
    ]


class TuneRankTest(unittest.TestCase):
    def test_pipeline_keys_and_rejections(self):
        rows = make_rows(META, [10] * 3)
        tile = "gemv.grouped.tile32.v1"
        for u in (1, 2, 4):
            for p in range(3):
                rows += make_rows(tile, [10 - u - p] * 3, unroll=u, prefetch=p)
        result = rank(rows)
        self.assertEqual(len(result["ranked"]), 10)
        self.assertEqual(result["winner"], tile + "@128-u4-p2")
        best = result["ranked"][0]
        self.assertEqual((best["unroll"], best["prefetch"]), (4, 2))
        for options in (
            {"unroll": 3},
            {"prefetch": -1},
            {"prefetch": True},
            {"unroll": 4, "threads": 64},
            {"prefetch": 3},
        ):
            with self.assertRaises(ValueError):
                rank(rows + make_rows(tile, [1] * 3, **options))
        with self.assertRaises(ValueError):
            rank(rows + make_rows(GROUPED, [1] * 3, prefetch=1))

    def test_empty_rows_raises(self):
        with self.assertRaises(ValueError):
            rank([])

    def test_invalid_meta_raises(self):
        cases = (
            {"correct": False},
            {"rel_l2": 1e-5},
            {"meta_exact": False, "meta_rel_l2": 1e-4},
        )
        for bad in cases:
            with self.subTest(bad=bad):
                rows = make_rows(META, [10.0] * 3, **bad) + make_rows(
                    GROUPED, [9.0] * 3
                )
                with self.assertRaises(ValueError):
                    rank(rows)

    def test_wrong_or_inaccurate_fast_kernels_rejected(self):
        rows = (
            make_rows(META, [10.0] * 3)
            + make_rows(GROUPED, [1.0] * 3, correct=False)
            + make_rows(LUT, [2.0] * 3, rel_l2=1e-5)
        )
        out = rank(rows)
        self.assertEqual(out["winner"], META)
        self.assertEqual([r["kernel_id"] for r in out["ranked"]], [META])
        self.assertTrue(out["rejected"][GROUPED])
        self.assertTrue(out["rejected"][LUT])

    def test_meta_exact_default_and_opt_in_grouped_only(self):
        rows = (
            make_rows(META, [10.0] * 3)
            + make_rows(GROUPED, [6.0] * 3, meta_exact=False, meta_rel_l2=1e-4)
            + make_rows(LUT, [4.0] * 3, meta_exact=False, meta_rel_l2=1e-4)
        )
        default = rank(rows)
        self.assertEqual(default["winner"], META)
        self.assertEqual(set(default["rejected"]), {GROUPED, LUT})

        relaxed = rank(rows, max_meta_l2=1e-3)
        self.assertEqual(relaxed["winner"], GROUPED)
        self.assertEqual([r["kernel_id"] for r in relaxed["ranked"]], [GROUPED, META])
        self.assertIn(LUT, relaxed["rejected"])
        self.assertNotIn(GROUPED, relaxed["rejected"])

        too_tight = rank(rows, max_meta_l2=5e-5)
        self.assertEqual(too_tight["winner"], META)
        self.assertEqual(set(too_tight["rejected"]), {GROUPED, LUT})

    def test_ties_prefer_meta(self):
        rows = (
            make_rows(GROUPED, [10.0] * 3)
            + make_rows(LUT, [10.0] * 3)
            + make_rows(META, [10.0] * 3)
        )
        out = rank(rows)
        self.assertEqual(out["winner"], META)
        self.assertEqual(out["ranked"][0]["kernel_id"], META)

    def test_median_outlier_and_seed_independent_order(self):
        base = (
            make_rows(META, [12.0] * 3)
            + make_rows(GROUPED, [10.0, 11.0, 999.0], p95s=[11.0, 12.0, 1000.0])
            + make_rows(LUT, [13.0, 14.0, 15.0])
        )
        expected = rank(base)
        self.assertEqual(expected["winner"], GROUPED)
        self.assertEqual(
            [(r["kernel_id"], r["p50_us"]) for r in expected["ranked"]],
            [(GROUPED, 11.0), (META, 12.0), (LUT, 14.0)],
        )
        for seed in (0, 7, 42):
            shuffled = list(base)
            random.Random(seed).shuffle(shuffled)
            self.assertEqual(rank(shuffled), expected)


class TunePipelineTest(unittest.TestCase):
    def test_repeated_binary_runs(self):
        from pathlib import Path
        from unittest.mock import patch

        from tools.checkpoint import REVISION
        from tools.tune import tune

        binary = Path(__file__)
        plan = [
            {
                "kernel_id": kid,
                "threads": threads,
                "lanes": 32,
                "m": 1,
                "n": 6656,
                "k": 4096,
                "op": "o",
                "binary_bytes": binary.stat().st_size,
            }
            for kid, threads in [
                (META, 128),
                ("gemv.grouped.tile32.v1", 64),
                ("gemv.grouped.tile32.v1", 256),
                (LUT, 128),
            ]
        ]
        rows = [
            {
                **item,
                "backend": "hip",
                "revision": REVISION,
                "layout": "mi50-v1",
                "dtype": "w4a8-f32",
                "seed": 906,
                "wave": 64,
                "device": "mock gfx906",
                "warmup": 6,
                "stack": "mock",
                "flags": "mock",
                "repeats": 60,
                "lds_bytes": 0,
                "correct": True,
                "meta_exact": True,
                "rel_l2": 0,
                "meta_rel_l2": 0,
                "gpu_p50_us": 10 - i,
                "gpu_p95_us": 11 - i,
            }
            for i, item in enumerate(plan)
        ]
        rows[-1].update(correct=False, reason="wrong answer")
        del rows[-1]["gpu_p50_us"], rows[-1]["gpu_p95_us"]

        def simulate(last):
            with patch("tools.tune._read", side_effect=[plan, rows, rows, last]):
                return tune(binary, ["o.bin"])

        shape = simulate(rows)["shapes"][0]
        self.assertEqual(shape["winner"], "gemv.grouped.tile32.v1@256")
        self.assertEqual(shape["rejected"][LUT], "wrong answer")
        self.assertEqual(shape["ranked"][0]["p50_range_us"], 0)
        for last in [
            rows[:-1],
            rows + [rows[0]],
            [],
            *[
                [{**rows[0], key: val}, *rows[1:]]
                for key, val in (
                    ("seed", 907),
                    ("repeats", 80),
                    ("stack", "changed"),
                    ("wave", 32),
                    ("lanes", 8),
                    ("lds_bytes", 65537),
                )
            ],
        ]:
            with self.assertRaises(ValueError):
                simulate(last)

    def test_reject_invalid_timings_and_trials(self):
        rows = make_rows(META, [10] * 3)
        with self.assertRaises(ValueError):
            rank(rows + rows)
        with self.assertRaises(ValueError):
            rank(rows, max_meta_l2=float("nan"))
        for other in (
            make_rows(GROUPED, [1, 1]),
            make_rows(GROUPED, [0, 0, 0]),
            make_rows(GROUPED, [3, 3, 3], p95s=[1, 1, 1]),
        ):
            self.assertIn(GROUPED, rank(rows + other)["rejected"])
