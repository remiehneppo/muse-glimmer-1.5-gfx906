import math
import unittest

from tools.bench_ffn import check_rows
from tools.checkpoint import REVISION

MODES = ("meta", "grouped", "bf16_lut")
ERRORS = (
    "pre_rel_l2",
    "pairs_rel_l2",
    "z_rel_l2",
    "down_rel_l2",
    "norm_rel_l2",
    "output_rel_l2",
)
TIMINGS = ("split_p50_us", "split_p95_us", "fused_p50_us", "fused_p95_us")
COMMON_KEYS = (
    "mode",
    "backend",
    "revision",
    "pre_codes_changed",
    "down_codes_changed",
    "pre_scale_changed",
    "down_scale_changed",
    *ERRORS,
)
HIP_KEYS = (
    "split_exact",
    "split_launches",
    "fused_launches",
    "intermediate_bytes",
    *TIMINGS,
)


def make_rows(backend="cpu"):
    rows = []
    for mode in MODES:
        row = {
            "mode": mode,
            "backend": backend,
            "revision": REVISION,
            "pre_codes_changed": 0,
            "down_codes_changed": 0,
            "pre_rel_l2": 0.0,
            "pairs_rel_l2": 0.0,
            "z_rel_l2": 0.0,
            "down_rel_l2": 0.0,
            "output_rel_l2": 0.0,
            "norm_rel_l2": 0.0,
            "pre_scale_changed": 0,
            "down_scale_changed": 0,
        }
        if mode == "grouped":
            row.update(output_meta_a8_rel_l2=0.01, output_vs_control_rel_l2=0.03)
        if backend == "hip":
            row.update(
                split_exact=True,
                split_launches=10,
                fused_launches=6,
                intermediate_bytes=1234,
                split_p50_us=10.0,
                split_p95_us=12.0,
                fused_p50_us=8.0,
                fused_p95_us=9.0,
            )
        rows.append(row)
    return rows


class FfnRowsTest(unittest.TestCase):
    def test_valid_rows(self):
        self.assertIsNone(check_rows(make_rows("cpu")))
        self.assertIsNone(check_rows(make_rows("hip")))

        drift = make_rows("cpu")
        for row in drift:
            row["pre_codes_changed"] = 6656
            row["down_codes_changed"] = 19968
            for key in ERRORS:
                row[key] = 1e6
        self.assertIsNone(check_rows(drift))

        boundary = make_rows("hip")
        for row in boundary:
            row.update(
                intermediate_bytes=1,
                split_p50_us=10.0,
                split_p95_us=10.0,
                fused_p50_us=15.0,
                fused_p95_us=15.0,
            )
        self.assertIsNone(check_rows(boundary))

    def test_invalid_shape_order_and_identity(self):
        cases = {
            "none": None,
            "dict": {},
            "tuple": tuple(make_rows()),
            "empty": [],
            "short": make_rows()[:2],
            "long": make_rows() + [make_rows()[0]],
            "non_dict": [make_rows()[0], None, make_rows()[2]],
        }
        for name, bad in cases.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                check_rows(bad)

        for modes in (
            ("grouped", "meta", "bf16_lut"),
            ("meta", "meta", "bf16_lut"),
            ("meta", "grouped", "other"),
        ):
            rows = make_rows()
            for row, mode in zip(rows, modes):
                row["mode"] = mode
            with self.subTest(modes=modes), self.assertRaises(ValueError):
                check_rows(rows)

        for backend in ("gpu", "", None):
            rows = make_rows()
            for row in rows:
                row["backend"] = backend
            with self.subTest(backend=backend), self.assertRaises(ValueError):
                check_rows(rows)

        mixed_cpu = make_rows("cpu")
        mixed_cpu[2]["backend"] = "hip"
        mixed_hip = make_rows("hip")
        mixed_hip[1]["backend"] = "cpu"
        for name, rows in (("mixed_cpu", mixed_cpu), ("mixed_hip", mixed_hip)):
            with self.subTest(case=name), self.assertRaises(ValueError):
                check_rows(rows)

        for rev in ("wrong", "", None):
            rows = make_rows()
            rows[2]["revision"] = rev
            with self.subTest(revision=rev), self.assertRaises(ValueError):
                check_rows(rows)

    def test_missing_required_keys(self):
        for key in COMMON_KEYS:
            rows = make_rows("cpu")
            del rows[0][key]
            with self.subTest(backend="cpu", key=key), self.assertRaises(ValueError):
                check_rows(rows)

        for key in HIP_KEYS:
            rows = make_rows("hip")
            del rows[2][key]
            with self.subTest(backend="hip", key=key), self.assertRaises(ValueError):
                check_rows(rows)

    def test_invalid_counts_and_errors(self):
        for key, bad_values in (
            ("pre_codes_changed", (-1, 6657, 0.0, True, "0")),
            ("down_codes_changed", (-1, 19969, 0.0, True, "0")),
        ):
            for value in bad_values:
                rows = make_rows("cpu")
                rows[1][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    check_rows(rows)

        for key in ERRORS:
            for value in (-1e-6, math.nan, math.inf, -math.inf, True, "0.0", None):
                rows = make_rows("cpu")
                rows[0][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    check_rows(rows)

    def test_invalid_control(self):
        for key in (
            "output_meta_a8_rel_l2",
            "output_vs_control_rel_l2",
            "down_scale_changed",
            "pre_scale_changed",
        ):
            rows = make_rows()
            rows[1][key] = float("nan")
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_rows(rows)

    def test_invalid_hip_fields(self):
        bad_fields = (
            ("split_exact", (False, 1, "true", None)),
            ("split_launches", (9, 11, 10.0, True)),
            ("fused_launches", (5, 7, 6.0, True)),
            ("intermediate_bytes", (0, -1, 1.0, True, "1")),
        )
        for key, values in bad_fields:
            for value in values:
                rows = make_rows("hip")
                rows[1][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    check_rows(rows)

        for key in TIMINGS:
            for value in (0.0, -1.0, math.nan, math.inf, -math.inf, True, "1.0"):
                rows = make_rows("hip")
                rows[2][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    check_rows(rows)

        for p50, p95 in (
            ("split_p50_us", "split_p95_us"),
            ("fused_p50_us", "fused_p95_us"),
        ):
            rows = make_rows("hip")
            rows[0][p50], rows[0][p95] = 12.0, 10.0
            with self.subTest(order=(p50, p95)), self.assertRaises(ValueError):
                check_rows(rows)


if __name__ == "__main__":
    unittest.main()
