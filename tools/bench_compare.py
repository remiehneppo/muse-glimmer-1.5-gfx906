"""Regression gate comparing JSONL benchmark reports across identical modes."""

import argparse
import json
import math
import sys
from pathlib import Path

MODES = ("meta", "grouped", "bf16_lut")
MODE_ORDER = {mode: idx for idx, mode in enumerate(MODES)}
MAX_REL_L2 = 1e-5
DEFAULT_MAX_REGRESSION = 0.05

CATALOG_KEYS = ("kernel_id", "op", "dtype")
STRING_KEYS = ("mode", "revision", "device", "stack", "flags", "layout")
POSITIVE_INT_KEYS = ("m", "n", "k", "warmup", "repeats")
ERROR_KEYS = (
    "rel_l2",
    "max_abs",
    "meta_rel_l2",
    "meta_max_abs",
)
TIMING_KEYS = ("gpu_p50_us", "gpu_p95_us", "wall_p50_us", "wall_p95_us")
PROVENANCE_KEYS = (
    "revision",
    "device",
    "stack",
    "flags",
    "layout",
    "seed",
    "warmup",
    "repeats",
)
REQUIRED_KEYS = (
    set(STRING_KEYS)
    | {"seed", "correct"}
    | set(POSITIVE_INT_KEYS)
    | set(ERROR_KEYS)
    | set(TIMING_KEYS)
)


def _reject_constant(token):
    raise ValueError(f"non-finite JSON constant: {token}")


def _no_duplicate_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def _as_finite_float(value, name):
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _validate_entry(raw, source, line_no):
    loc = f"{source}:{line_no}"
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{loc}: expected JSON object")
    missing = sorted(REQUIRED_KEYS - raw.keys())
    if missing:
        raise ValueError(f"{loc}: missing required keys: {', '.join(missing)}")

    entry = {}
    for key in STRING_KEYS:
        val = raw[key]
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{loc}: {key} must be a non-empty string")
        entry[key] = val

    # Legacy reports lack the whole descriptor. Never mix partial descriptors.
    if any(key in raw for key in CATALOG_KEYS):
        for key in CATALOG_KEYS:
            value = raw.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{loc}: invalid catalog field {key}")
            entry[key] = value

    if entry["mode"] not in MODE_ORDER:
        raise ValueError(
            f"{loc}: invalid mode {entry['mode']!r}; expected one of {', '.join(MODES)}"
        )

    seed = raw["seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError(f"{loc}: seed must be a uint32")
    entry["seed"] = seed

    for key in POSITIVE_INT_KEYS:
        val = raw[key]
        if type(val) is not int or val <= 0:
            raise ValueError(f"{loc}: {key} must be a positive integer")
        entry[key] = val

    correct = raw["correct"]
    if type(correct) is not bool:
        raise ValueError(f"{loc}: correct must be a boolean")
    entry["correct"] = correct

    for key in ERROR_KEYS:
        val = _as_finite_float(raw[key], f"{loc}: {key}")
        if val < 0.0:
            raise ValueError(f"{loc}: {key} must be non-negative")
        entry[key] = val

    for key in TIMING_KEYS:
        val = _as_finite_float(raw[key], f"{loc}: {key}")
        if val <= 0.0:
            raise ValueError(f"{loc}: {key} must be positive")
        entry[key] = val

    if entry["gpu_p95_us"] < entry["gpu_p50_us"]:
        raise ValueError(f"{loc}: gpu_p95_us must be >= gpu_p50_us")
    if entry["wall_p95_us"] < entry["wall_p50_us"]:
        raise ValueError(f"{loc}: wall_p95_us must be >= wall_p50_us")

    if not entry["correct"]:
        raise ValueError(f"{loc}: wrong result (correct is false)")
    limit = MAX_REL_L2
    if entry["rel_l2"] >= limit:
        raise ValueError(f"{loc}: wrong result (rel_l2={entry['rel_l2']} >= {limit})")

    if entry["mode"] in ("meta", "bf16_lut") and (
        entry["meta_rel_l2"] != entry["rel_l2"]
        or entry["meta_max_abs"] != entry["max_abs"]
    ):
        raise ValueError(f"{loc}: wrong result (inconsistent Meta error)")
    return entry


def load_report(path):
    """Load, validate, and index a JSONL benchmark report by (m, n, k, mode)."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"report not found: {path}")

    entries = {}
    shapes = set()
    provenance = None
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            text = line.strip()
            if not text:
                continue
            try:
                raw = json.loads(
                    text,
                    parse_constant=_reject_constant,
                    object_pairs_hook=_no_duplicate_keys,
                )
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc.msg}") from exc

            entry = _validate_entry(raw, path, line_no)
            shape = (entry["m"], entry["n"], entry["k"])
            key = (*shape, entry["mode"])
            if key in entries:
                raise ValueError(f"{path}:{line_no}: duplicate entry for {key}")

            row_prov = {k: entry[k] for k in PROVENANCE_KEYS}
            if provenance is None:
                provenance = row_prov
            elif row_prov != provenance:
                raise ValueError(f"{path}:{line_no}: inconsistent provenance in report")

            entries[key] = entry
            shapes.add(shape)

    if not entries:
        raise ValueError(f"empty report: {path}")

    if len({"kernel_id" in row for row in entries.values()}) != 1:
        raise ValueError("inconsistent catalog metadata")
    expected_modes = set(MODES)
    for shape in sorted(shapes):
        present = {mode for mode in MODES if (*shape, mode) in entries}
        missing = sorted(expected_modes - present, key=MODE_ORDER.__getitem__)
        if missing:
            raise ValueError(
                f"{path}: incomplete modes for shape {shape}: missing {', '.join(missing)}"
            )

        if "kernel_id" in entries[(*shape, "meta")]:
            rows = [entries[(*shape, mode)] for mode in MODES]
            if len({(r["op"], r["dtype"]) for r in rows}) != 1 or len(
                {r["kernel_id"] for r in rows}
            ) != len(MODES):
                raise ValueError(f"inconsistent catalog for shape {shape}")

    return {"provenance": provenance, "shapes": shapes, "entries": entries}


def compare_reports(base_path, candidate_path, max_regression=DEFAULT_MAX_REGRESSION):
    """Compare candidate against baseline per shape and mode without cross-mode ranking."""
    threshold = _as_finite_float(max_regression, "max_regression")
    if threshold < 0.0:
        raise ValueError("max_regression must be non-negative")

    base = load_report(base_path)
    cand = load_report(candidate_path)

    diff_prov = [
        k for k in PROVENANCE_KEYS if base["provenance"][k] != cand["provenance"][k]
    ]
    if diff_prov:
        raise ValueError(f"provenance mismatch: {', '.join(diff_prov)}")

    missing_base = sorted(cand["shapes"] - base["shapes"])
    if missing_base:
        raise ValueError(f"missing baseline for shape(s): {missing_base}")
    missing_cand = sorted(base["shapes"] - cand["shapes"])
    if missing_cand:
        raise ValueError(f"incomplete candidate; missing shape(s): {missing_cand}")

    comparisons = []
    regressions = []
    for shape in sorted(base["shapes"]):
        m, n, k = shape
        for mode in MODES:
            b = base["entries"][(m, n, k, mode)]
            c = cand["entries"][(m, n, k, mode)]
            if any(b.get(key) != c.get(key) for key in CATALOG_KEYS):
                raise ValueError(f"catalog mismatch for shape {shape}, mode {mode}")
            metrics = {}
            mode_ok = True
            for metric in TIMING_KEYS:
                b_val = b[metric]
                c_val = c[metric]
                reg = (c_val - b_val) / b_val
                ok = reg <= threshold
                metrics[metric] = {
                    "base": b_val,
                    "candidate": c_val,
                    "regression": reg,
                    "ok": ok,
                }
                if not ok:
                    mode_ok = False
                    regressions.append(
                        {
                            "shape": {"m": m, "n": n, "k": k},
                            "mode": mode,
                            "metric": metric,
                            "base": b_val,
                            "candidate": c_val,
                            "regression": reg,
                        }
                    )
            comparisons.append(
                {
                    "shape": {"m": m, "n": n, "k": k},
                    "mode": mode,
                    "rel_l2": c["rel_l2"],
                    "max_abs": c["max_abs"],
                    "meta_rel_l2": c["meta_rel_l2"],
                    "meta_max_abs": c["meta_max_abs"],
                    "metrics": metrics,
                    "ok": mode_ok,
                }
            )

    return {
        "ok": not regressions,
        "max_regression": threshold,
        "provenance": base["provenance"],
        "comparisons": comparisons,
        "regressions": regressions,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Baseline JSONL report")
    parser.add_argument("candidate", type=Path, help="Candidate JSONL report")
    parser.add_argument(
        "--max-regression",
        type=float,
        default=DEFAULT_MAX_REGRESSION,
        help=f"Maximum allowed fractional regression (default: {DEFAULT_MAX_REGRESSION})",
    )
    args = parser.parse_args(argv)
    try:
        result = compare_reports(args.base, args.candidate, args.max_regression)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, allow_nan=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
