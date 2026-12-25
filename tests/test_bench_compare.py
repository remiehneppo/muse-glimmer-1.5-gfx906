import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

from tools.bench_compare import MODES, compare_reports, main

REVISION = "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"


def make_entry(mode, m=1, n=4096, k=6656, **overrides):
    entry = {
        "mode": mode,
        "revision": REVISION,
        "device": "gfx906",
        "stack": "rocm-6.2",
        "flags": "-O3",
        "layout": "mi50-v1",
        "seed": 906,
        "m": m,
        "n": n,
        "k": k,
        "warmup": 2,
        "repeats": 10,
        "correct": True,
        "rel_l2": 1e-6,
        "meta_max_abs": 1e-5,
        "max_abs": 1e-5,
        "meta_rel_l2": 2e-3 if mode == "grouped" else 1e-6,
        "gpu_p50_us": 100.0,
        "gpu_p95_us": 110.0,
        "wall_p50_us": 120.0,
        "wall_p95_us": 130.0,
    }
    entry.update(overrides)
    return entry


def make_shape_entries(shape=(1, 4096, 6656), overrides=None, per_mode=None):
    m, n, k = shape
    rows = []
    for mode in MODES:
        kw = {}
        if overrides:
            kw.update(overrides)
        if per_mode and mode in per_mode:
            kw.update(per_mode[mode])
        entry = make_entry(mode, m=m, n=n, k=k)
        entry.update(kw)
        rows.append(entry)
    return rows


def write_jsonl(path, rows):
    lines = [row if isinstance(row, str) else json.dumps(row) for row in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


class BenchCompareTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _paths(self, base_rows, cand_rows):
        base = self.root / "base.jsonl"
        cand = self.root / "cand.jsonl"
        write_jsonl(base, base_rows)
        write_jsonl(cand, cand_rows)
        return base, cand

    def test_pass_same_mode_ignores_extras_and_meta_rel_l2(self):
        base_rows = make_shape_entries(
            overrides={"extra_base": "ignored"},
            per_mode={
                "meta": {"gpu_p50_us": 500.0, "gpu_p95_us": 520.0},
                "grouped": {"gpu_p50_us": 200.0, "gpu_p95_us": 220.0},
                "bf16_lut": {"gpu_p50_us": 100.0, "gpu_p95_us": 110.0},
            },
        ) + make_shape_entries((1, 256, 6656))
        cand_rows = make_shape_entries(
            overrides={"extra_cand": {"vgpr": 64}},
            per_mode={
                # At exact 5% boundary on bf16_lut; faster on meta/grouped.
                "meta": {"gpu_p50_us": 490.0, "gpu_p95_us": 510.0},
                "grouped": {
                    "meta_rel_l2": 0.9,
                    "gpu_p50_us": 195.0,
                    "gpu_p95_us": 215.0,
                },
                "bf16_lut": {"gpu_p50_us": 105.0, "gpu_p95_us": 115.5},
            },
        ) + make_shape_entries((1, 256, 6656))
        base, cand = self._paths(base_rows, cand_rows)

        result = compare_reports(base, cand, max_regression=0.05)
        self.assertTrue(result["ok"])
        self.assertEqual(result["regressions"], [])
        self.assertEqual(
            [(c["shape"]["n"], c["mode"]) for c in result["comparisons"]],
            [(256, m) for m in MODES] + [(4096, m) for m in MODES],
        )
        # Never ranks across modes: output keys exclude ranking fields.
        for item in result["comparisons"]:
            self.assertEqual(
                set(item.keys()),
                {
                    "shape",
                    "mode",
                    "rel_l2",
                    "max_abs",
                    "meta_rel_l2",
                    "meta_max_abs",
                    "metrics",
                    "ok",
                },
            )
            if item["shape"]["n"] == 4096 and item["mode"] == "grouped":
                self.assertEqual(item["meta_rel_l2"], 0.9)

    def test_catalog_identity(self):
        rows = make_shape_entries((1, 6656, 4096))
        for row in rows:
            row.update(kernel_id=f"gemv.{row['mode']}.v1", op="o", dtype="w4a8-f32")
        self.assertTrue(compare_reports(*self._paths(rows, rows))["ok"])
        for field in ("kernel_id", "op", "dtype"):
            other = [r.copy() for r in rows]
            other[0][field] = "changed"
            with self.assertRaisesRegex(ValueError, "catalog"):
                compare_reports(*self._paths(rows, other))
            del other[0][field]
            with self.assertRaisesRegex(ValueError, "catalog"):
                compare_reports(*self._paths(rows, other))
        with self.assertRaisesRegex(ValueError, "catalog"):
            compare_reports(*self._paths(rows, make_shape_entries((1, 6656, 4096))))

    def test_cli_pass_and_regression_exit_codes(self):
        base, cand_ok = self._paths(
            make_shape_entries(), make_shape_entries(overrides={"gpu_p50_us": 105.0})
        )
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "tools.bench_compare",
                str(base),
                str(cand_ok),
                "--max-regression",
                "0.05",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["ok"])

        cand_bad = self.root / "cand_bad.jsonl"
        write_jsonl(
            cand_bad,
            make_shape_entries(per_mode={"grouped": {"wall_p95_us": 137.0}}),
        )
        proc_bad = subprocess.run(
            [
                sys.executable,
                "-m",
                "tools.bench_compare",
                str(base),
                str(cand_bad),
                "--max-regression",
                "0.05",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_bad.returncode, 1)
        bad_payload = json.loads(proc_bad.stdout)
        self.assertFalse(bad_payload["ok"])
        self.assertEqual(len(bad_payload["regressions"]), 1)
        self.assertEqual(bad_payload["regressions"][0]["mode"], "grouped")
        self.assertEqual(bad_payload["regressions"][0]["metric"], "wall_p95_us")

    def test_detects_regression_on_every_timing_metric(self):
        for metric, bad_val in (
            ("gpu_p50_us", 105.1),
            ("gpu_p95_us", 115.6),
            ("wall_p50_us", 126.1),
            ("wall_p95_us", 136.6),
        ):
            with self.subTest(metric=metric):
                base, cand = self._paths(
                    make_shape_entries(),
                    make_shape_entries(per_mode={"meta": {metric: bad_val}}),
                )
                result = compare_reports(base, cand, max_regression=0.05)
                self.assertFalse(result["ok"])
                self.assertEqual(
                    [(r["mode"], r["metric"]) for r in result["regressions"]],
                    [("meta", metric)],
                )

    def test_wrong_results_fail_closed(self):
        cases = (
            ("lut_mismatch", make_shape_entries(), {"meta_rel_l2": 0.1}),
            ("cand_correct_false", make_shape_entries(), {"correct": False}),
            ("cand_rel_l2_boundary", make_shape_entries(), {"rel_l2": 1e-5}),
            ("cand_rel_l2_high", make_shape_entries(), {"rel_l2": 2e-5}),
        )
        for name, base_rows, bad in cases:
            with self.subTest(case=name):
                base, cand = self._paths(
                    base_rows, make_shape_entries(per_mode={"bf16_lut": bad})
                )
                with self.assertRaisesRegex(ValueError, "wrong result"):
                    compare_reports(base, cand)

        base, cand = self._paths(
            make_shape_entries(per_mode={"meta": {"correct": False}}),
            make_shape_entries(),
        )
        with self.assertRaisesRegex(ValueError, "wrong result"):
            compare_reports(base, cand)

    def test_invalid_metrics_and_types_fail_closed(self):
        bad_overrides = [
            ("neg_rel_l2", {"rel_l2": -1e-7}),
            ("neg_max_abs", {"max_abs": -0.1}),
            ("neg_meta_rel_l2", {"meta_rel_l2": -1e-3}),
            ("zero_gpu_p50", {"gpu_p50_us": 0.0}),
            ("neg_wall_p95", {"wall_p95_us": -1.0}),
            ("gpu_p95_lt_p50", {"gpu_p50_us": 120.0, "gpu_p95_us": 110.0}),
            ("wall_p95_lt_p50", {"wall_p50_us": 140.0, "wall_p95_us": 130.0}),
            ("bool_timing", {"gpu_p50_us": True}),
            ("str_timing", {"wall_p50_us": "120.0"}),
            ("negative_seed", {"seed": -1}),
            ("bool_seed", {"seed": True}),
            ("float_m", {"m": 1.0}),
            ("zero_warmup", {"warmup": 0}),
            ("neg_repeats", {"repeats": -1}),
            ("int_correct", {"correct": 1}),
            ("empty_device", {"device": "  "}),
            ("bad_mode", {"mode": "scalar"}),
            ("missing_flags", {"flags": ""}),
        ]
        for name, override in bad_overrides:
            with self.subTest(case=name):
                rows = make_shape_entries(per_mode={"grouped": override})
                base, cand = self._paths(make_shape_entries(), rows)
                with self.assertRaises(ValueError):
                    compare_reports(base, cand)

        for token in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(json_constant=token):
                rows = make_shape_entries()
                bad_line = json.dumps(rows[0]).replace("100.0", token, 1)
                base, cand = self._paths(
                    make_shape_entries(), [bad_line, rows[1], rows[2]]
                )
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    compare_reports(base, cand)

        # Duplicate JSON key inside one line.
        rows = make_shape_entries()
        dup_key_line = json.dumps(rows[0])[:-1] + ', "gpu_p50_us": 100.0}'
        base, cand = self._paths(make_shape_entries(), [dup_key_line, rows[1], rows[2]])
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            compare_reports(base, cand)

        # Invalid max_regression.
        base, cand = self._paths(make_shape_entries(), make_shape_entries())
        for bad_thresh in (-0.01, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                compare_reports(base, cand, max_regression=bad_thresh)

    def test_provenance_mismatch_fails_closed(self):
        for key, other in (
            ("revision", "deadbeef"),
            ("device", "gfx908"),
            ("stack", "rocm-6.3"),
            ("flags", "-O2"),
            ("layout", "mi50-v2"),
            ("seed", 907),
            ("warmup", 5),
            ("repeats", 20),
        ):
            with self.subTest(key=key):
                base, cand = self._paths(
                    make_shape_entries(), make_shape_entries(overrides={key: other})
                )
                with self.assertRaisesRegex(ValueError, f"provenance mismatch.*{key}"):
                    compare_reports(base, cand)

        # Mixed provenance inside a single report.
        mixed = make_shape_entries(per_mode={"bf16_lut": {"stack": "rocm-6.3"}})
        base, cand = self._paths(make_shape_entries(), mixed)
        with self.assertRaisesRegex(ValueError, "inconsistent provenance"):
            compare_reports(base, cand)

    def test_missing_baseline_duplicate_and_incomplete_fail_closed(self):
        # Missing baseline shape.
        base, cand = self._paths(
            make_shape_entries((1, 4096, 6656)),
            make_shape_entries((1, 4096, 6656)) + make_shape_entries((1, 256, 6656)),
        )
        with self.assertRaisesRegex(ValueError, "missing baseline"):
            compare_reports(base, cand)

        # Missing candidate shape.
        base, cand = self._paths(
            make_shape_entries((1, 4096, 6656)) + make_shape_entries((1, 256, 6656)),
            make_shape_entries((1, 4096, 6656)),
        )
        with self.assertRaisesRegex(ValueError, "incomplete candidate"):
            compare_reports(base, cand)

        # Duplicate entry.
        dup_rows = make_shape_entries()
        dup_rows.append(dup_rows[0])
        base, cand = self._paths(make_shape_entries(), dup_rows)
        with self.assertRaisesRegex(ValueError, "duplicate entry"):
            compare_reports(base, cand)

        # Missing mode for shape.
        base, cand = self._paths(make_shape_entries(), make_shape_entries()[:2])
        with self.assertRaisesRegex(ValueError, "incomplete modes"):
            compare_reports(base, cand)

        # Missing required key.
        rows = make_shape_entries()
        del rows[0]["layout"]
        base, cand = self._paths(make_shape_entries(), rows)
        with self.assertRaisesRegex(ValueError, "missing required keys"):
            compare_reports(base, cand)

        # Empty report.
        base, cand = self._paths(make_shape_entries(), [])
        with self.assertRaisesRegex(ValueError, "empty report"):
            compare_reports(base, cand)

        # CLI error returns 1.
        with redirect_stderr(StringIO()) as err:
            self.assertEqual(main([str(base), str(cand)]), 1)
        self.assertIn("empty report", err.getvalue())


if __name__ == "__main__":
    unittest.main()
