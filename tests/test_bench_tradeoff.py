import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

from tools.bench_tradeoff import MODES, build_tradeoff, main

REVISION = "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"
MODE_KEYS = {
    "mode",
    "gpu_p50_us",
    "gpu_p95_us",
    "speedup_gpu_p50_vs_meta",
    "speedup_gpu_p95_vs_meta",
    "meta_rel_l2",
    "meta_max_abs",
}


def make_entry(mode, m=1, n=4096, k=6656, **overrides):
    rel_l2 = 1e-6
    max_abs = 1e-5
    if mode == "grouped":
        meta_rel_l2, meta_max_abs = 2e-3, 3e-2
    else:
        meta_rel_l2, meta_max_abs = rel_l2, max_abs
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
        "rel_l2": rel_l2,
        "max_abs": max_abs,
        "meta_rel_l2": meta_rel_l2,
        "meta_max_abs": meta_max_abs,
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


class BenchTradeoffTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, rows, name="report.jsonl"):
        path = self.root / name
        write_jsonl(path, rows)
        return path

    def test_valid_report_speedups_errors_and_no_ranking(self):
        rows_large = make_shape_entries(
            (1, 4096, 6656),
            overrides={"num_regs": 32, "lds_bytes": 0},
            per_mode={
                "meta": {
                    "gpu_p50_us": 400.0,
                    "gpu_p95_us": 440.0,
                },
                "grouped": {
                    "gpu_p50_us": 200.0,
                    "gpu_p95_us": 220.0,
                    "meta_rel_l2": 0.02,
                    "meta_max_abs": 0.15,
                },
                "bf16_lut": {
                    "gpu_p50_us": 100,
                    "gpu_p95_us": 110,
                },
            },
        )
        rows_small = make_shape_entries((1, 256, 6656))
        # Reversed input order and blank line must still output canonical shape/mode order.
        path = self._write(
            list(reversed(rows_large)) + [""] + list(reversed(rows_small))
        )

        result = build_tradeoff(path)
        self.assertEqual(set(result.keys()), {"provenance", "shapes"})
        self.assertEqual(result["provenance"]["revision"], REVISION)
        self.assertEqual([s["shape"]["n"] for s in result["shapes"]], [256, 4096])

        large = result["shapes"][1]
        self.assertEqual(set(large.keys()), {"shape", "modes"})
        self.assertEqual([m["mode"] for m in large["modes"]], list(MODES))
        for item in large["modes"]:
            self.assertEqual(set(item.keys()), MODE_KEYS)

        by_mode = {m["mode"]: m for m in large["modes"]}
        self.assertAlmostEqual(by_mode["meta"]["speedup_gpu_p50_vs_meta"], 1.0)
        self.assertAlmostEqual(by_mode["grouped"]["speedup_gpu_p50_vs_meta"], 2.0)
        self.assertAlmostEqual(by_mode["grouped"]["speedup_gpu_p95_vs_meta"], 2.0)
        self.assertAlmostEqual(by_mode["bf16_lut"]["speedup_gpu_p50_vs_meta"], 4.0)
        self.assertAlmostEqual(by_mode["bf16_lut"]["speedup_gpu_p95_vs_meta"], 4.0)

        self.assertEqual(by_mode["grouped"]["meta_rel_l2"], 0.02)
        self.assertEqual(by_mode["grouped"]["meta_max_abs"], 0.15)

    def test_cli_valid_and_invalid(self):
        path = self._write(
            make_shape_entries(
                per_mode={
                    "meta": {"gpu_p50_us": 200.0, "gpu_p95_us": 220.0},
                    "bf16_lut": {"gpu_p50_us": 50.0, "gpu_p95_us": 55.0},
                }
            )
        )
        proc = subprocess.run(
            [sys.executable, "-m", "tools.bench_tradeoff", str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stderr, "")
        payload = json.loads(proc.stdout)
        lut = payload["shapes"][0]["modes"][2]
        self.assertEqual(lut["mode"], "bf16_lut")
        self.assertAlmostEqual(lut["speedup_gpu_p50_vs_meta"], 4.0)

        bad_path = self._write(make_shape_entries()[:2], name="bad.jsonl")
        proc_bad = subprocess.run(
            [sys.executable, "-m", "tools.bench_tradeoff", str(bad_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_bad.returncode, 1)
        self.assertEqual(proc_bad.stdout, "")
        self.assertIn("incomplete modes", proc_bad.stderr)

        with redirect_stderr(StringIO()) as err:
            self.assertEqual(main([str(self.root / "missing.jsonl")]), 1)
        self.assertIn("report not found", err.getvalue())

    def test_missing_modes_duplicates_and_empty_fail_closed(self):
        for missing_mode in MODES:
            with self.subTest(missing_mode=missing_mode):
                rows = [r for r in make_shape_entries() if r["mode"] != missing_mode]
                with self.assertRaisesRegex(
                    ValueError, f"incomplete modes.*{missing_mode}"
                ):
                    build_tradeoff(self._write(rows))

        dup_rows = make_shape_entries()
        dup_rows.append(dup_rows[0])
        with self.assertRaisesRegex(ValueError, "duplicate entry"):
            build_tradeoff(self._write(dup_rows))

        with self.assertRaisesRegex(ValueError, "empty report"):
            build_tradeoff(self._write([]))

        with self.assertRaisesRegex(ValueError, "empty report"):
            build_tradeoff(self._write(["   ", ""]))

        with self.assertRaisesRegex(ValueError, "report not found"):
            build_tradeoff(self.root)

    def test_missing_required_keys_fail_closed(self):
        for key in (
            "meta_max_abs",
            "meta_rel_l2",
            "layout",
        ):
            with self.subTest(key=key):
                rows = make_shape_entries()
                del rows[0][key]
                with self.assertRaisesRegex(
                    ValueError, f"missing required keys.*{key}"
                ):
                    build_tradeoff(self._write(rows))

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
                rows = make_shape_entries(per_mode={"bf16_lut": {key: other}})
                with self.assertRaisesRegex(ValueError, "inconsistent provenance"):
                    build_tradeoff(self._write(rows))

        two_shapes = make_shape_entries((1, 256, 6656)) + make_shape_entries(
            (1, 4096, 6656), overrides={"stack": "rocm-6.3"}
        )
        with self.assertRaisesRegex(ValueError, "inconsistent provenance"):
            build_tradeoff(self._write(two_shapes))

    def test_wrong_results_and_invalid_values_fail_closed(self):
        wrong_cases = (
            ("correct_false", "meta", {"correct": False}),
            ("rel_l2_boundary", "meta", {"rel_l2": 1e-5, "meta_rel_l2": 1e-5}),
            ("rel_l2_high", "grouped", {"rel_l2": 2e-5}),
            ("meta_rel_mismatch", "meta", {"meta_rel_l2": 2e-6}),
            ("meta_max_mismatch", "bf16_lut", {"meta_max_abs": 2e-5}),
        )
        for name, mode, override in wrong_cases:
            with self.subTest(case=name):
                rows = make_shape_entries(per_mode={mode: override})
                with self.assertRaisesRegex(ValueError, "wrong result"):
                    build_tradeoff(self._write(rows))

        bad_overrides = [
            ("neg_meta_max_abs", {"meta_max_abs": -1e-5}),
            ("neg_meta_rel_l2", {"meta_rel_l2": -1e-5}),
            ("neg_rel_l2", {"rel_l2": -1e-7}),
            ("neg_max_abs", {"max_abs": -0.1}),
            ("zero_gpu_p50", {"gpu_p50_us": 0.0}),
            ("neg_wall_p95", {"wall_p95_us": -1.0}),
            ("gpu_p95_lt_p50", {"gpu_p50_us": 120.0, "gpu_p95_us": 110.0}),
            ("wall_p95_lt_p50", {"wall_p50_us": 140.0, "wall_p95_us": 130.0}),
            ("bool_timing", {"gpu_p50_us": True}),
            ("str_timing", {"wall_p50_us": "120.0"}),
            ("negative_seed", {"seed": -1}),
            ("large_seed", {"seed": 2**32}),
            ("bool_seed", {"seed": True}),
            ("float_m", {"m": 1.0}),
            ("zero_warmup", {"warmup": 0}),
            ("neg_repeats", {"repeats": -1}),
            ("int_correct", {"correct": 1}),
            ("empty_device", {"device": "  "}),
            ("bad_mode", {"mode": "scalar"}),
            ("empty_flags", {"flags": ""}),
        ]
        for name, override in bad_overrides:
            with self.subTest(case=name):
                rows = make_shape_entries(per_mode={"grouped": override})
                with self.assertRaises(ValueError):
                    build_tradeoff(self._write(rows))

        for raw_line in ("[]", "{}", '"str"', "123", "{bad json"):
            with self.subTest(raw_line=raw_line), self.assertRaises(ValueError):
                build_tradeoff(self._write([raw_line]))

        rows = make_shape_entries()
        for token in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(json_constant=token):
                bad_line = json.dumps(rows[0]).replace("100.0", token, 1)
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    build_tradeoff(self._write([bad_line] + rows[1:]))

        dup_key_line = json.dumps(rows[0])[:-1] + ', "gpu_p50_us": 100.0}'
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            build_tradeoff(self._write([dup_key_line] + rows[1:]))

        overflow_rows = make_shape_entries(
            per_mode={
                "meta": {"gpu_p50_us": 1e308, "gpu_p95_us": 1e308},
                "bf16_lut": {"gpu_p50_us": 1e-308, "gpu_p95_us": 1e-308},
            }
        )
        with self.assertRaisesRegex(ValueError, "must be a finite number"):
            build_tradeoff(self._write(overflow_rows))


if __name__ == "__main__":
    unittest.main()
