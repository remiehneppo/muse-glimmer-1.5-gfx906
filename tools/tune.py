"""Measure compiled GEMV configurations and rank repeated MI50 runs per shape."""

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median

from .bench_compare import (
    MAX_REL_L2,
    _as_finite_float,
    _no_duplicate_keys,
    _reject_constant,
)
from .checkpoint import REVISION

META = "gemv.meta.v1"
LUT = "gemv.bf16_lut.v1"
GROUPED = {"gemv.grouped.v1", "gemv.grouped_row.v1"}
TILES = {f"gemv.grouped.tile{n}.v1" for n in (8, 16, 32, 64)}
IDENTITY = (
    "revision",
    "device",
    "stack",
    "flags",
    "layout",
    "dtype",
    "seed",
    "binary_bytes",
    "wave",
    "warmup",
)


def _key(row):
    kernel = row["kernel_id"]
    threads = row.get("threads", 128)
    if kernel not in {META, LUT} | GROUPED | TILES:
        raise ValueError("unknown kernel")
    if type(threads) is not int or threads not in (
        (64, 128, 256) if kernel in TILES else (128,)
    ):
        raise ValueError("invalid workgroup")
    unroll = row.get("unroll", 1)
    depth = row.get("prefetch", 0)
    if (
        type(unroll) is not int
        or unroll not in (1, 2, 4)
        or type(depth) is not int
        or depth not in (0, 1, 2)
    ):
        raise ValueError("invalid pipeline")
    if (unroll, depth) != (1, 0):
        if kernel != "gemv.grouped.tile32.v1" or threads != 128:
            raise ValueError("pipeline not compiled")
        return f"{kernel}@128-u{unroll}-p{depth}"
    return kernel if threads == 128 else f"{kernel}@{threads}"


def _reject(row, limit):
    if row["correct"] is not True:
        return row.get("reason") or "incorrect"
    own = _as_finite_float(row["rel_l2"], "rel_l2")
    meta = _as_finite_float(row["meta_rel_l2"], "meta_rel_l2")
    if not 0 <= own < MAX_REL_L2 or meta < 0:
        return "reference error"
    if type(row["meta_exact"]) is not bool:
        return "missing Meta comparison"
    if not row["meta_exact"] and (
        row["kernel_id"] in (META, LUT) or limit is None or meta > limit
    ):
        return "Meta accuracy"
    p50 = _as_finite_float(row["gpu_p50_us"], "p50")
    p95 = _as_finite_float(row["gpu_p95_us"], "p95")
    if not 0 < p50 <= p95:
        return "invalid timing"
    return None


def rank(rows, max_meta_l2=None):
    if max_meta_l2 is not None and _as_finite_float(max_meta_l2, "max_meta_l2") < 0:
        raise ValueError("negative accuracy budget")
    trials = defaultdict(dict)
    for row in rows:
        key, trial = _key(row), row["trial"]
        if type(trial) is not int or trial < 0 or trial in trials[key]:
            raise ValueError("invalid or duplicate trial")
        trials[key][trial] = row
    base = trials.get(META, {})
    if len(base) < 3 or set(base) != set(range(len(base))):
        raise ValueError("need at least three consecutive Meta trials")
    rejected, ranked = {}, []
    for key, group in sorted(trials.items()):
        if group.keys() != base.keys():
            rejected[key] = "incomplete trials"
            continue
        samples = [group[t] for t in range(len(base))]
        reason = next(
            (bad for row in samples if (bad := _reject(row, max_meta_l2))), None
        )
        if reason:
            rejected[key] = reason
            continue
        p50 = [r["gpu_p50_us"] for r in samples]
        ranked.append(
            {
                "kernel_id": samples[0]["kernel_id"],
                "threads": samples[0].get("threads", 128),
                "unroll": samples[0].get("unroll", 1),
                "prefetch": samples[0].get("prefetch", 0),
                "p50_us": median(p50),
                "p95_us": median(r["gpu_p95_us"] for r in samples),
                "p50_range_us": max(p50) - min(p50),
                "meta_rel_l2": max(r["meta_rel_l2"] for r in samples),
                "candidate": key,
            }
        )
    if META in rejected:
        raise ValueError("invalid Meta baseline")
    ranked.sort(
        key=lambda r: (r["p50_us"], r["candidate"] != META, r["p95_us"], r["candidate"])
    )
    baseline = median(r["gpu_p50_us"] for r in base.values())
    for item in ranked:
        item["speedup_vs_meta"] = baseline / item["p50_us"]
    return {"winner": ranked[0]["candidate"], "ranked": ranked, "rejected": rejected}


def _read(binary, *args):
    proc = subprocess.run([binary, *args], capture_output=True, text=True, check=False)
    if proc.returncode:
        raise ValueError(proc.stderr.strip() or "benchmark failed")
    return [
        json.loads(
            line, parse_constant=_reject_constant, object_pairs_hook=_no_duplicate_keys
        )
        for line in proc.stdout.splitlines()
    ]


def tune(binary, files, runs=3, max_meta_l2=None):
    if max_meta_l2 is not None and _as_finite_float(max_meta_l2, "max_meta_l2") < 0:
        raise ValueError("negative accuracy budget")
    if runs < 3 or not files:
        raise ValueError("need input files and at least three runs")
    binary = Path(binary).resolve()
    plan = {}
    for row in _read(binary, "--tune-plan"):
        shape = tuple(row[k] for k in ("op", "m", "n", "k"))
        key = (shape, _key(row))
        if key in plan or row["binary_bytes"] != binary.stat().st_size:
            raise ValueError("duplicate configuration or binary mismatch")
        plan[key] = row
    if not plan:
        raise ValueError("empty tuning plan")
    identity = None
    results = defaultdict(list)
    for trial in range(runs):
        seen = set()
        counts = {}
        for row in _read(binary, "--tune", *files):
            shape = tuple(row[k] for k in ("op", "m", "n", "k"))
            key = (shape, _key(row))
            expected = plan.get(key)
            if not expected or key in seen or expected["lanes"] != row["lanes"]:
                raise ValueError("unplanned or duplicate configuration")
            seen.add(key)
            current = {k: row[k] for k in IDENTITY}
            if identity is None:
                identity = current
            if current != identity or row["binary_bytes"] != expected["binary_bytes"]:
                raise ValueError("benchmark provenance mismatch")
            if (
                row["revision"] != REVISION
                or row["backend"] != "hip"
                or row["wave"] != 64
                or row["layout"] != "mi50-v1"
                or row["dtype"] != "w4a8-f32"
                or "gfx906" not in row["device"]
            ):
                raise ValueError("unexpected model or device")
            if row["correct"] is True and (
                row["lds_bytes"] > 65536 or row["repeats"] < 60
            ):
                raise ValueError("unexpected resources or sample count")
            if row["repeats"] != counts.setdefault(shape, row["repeats"]):
                raise ValueError("inconsistent repeats")
            results[shape].append(dict(row, trial=trial))
        if len(results) != len(files) or seen != {k for k in plan if k[0] in results}:
            raise ValueError("incomplete benchmark")
    return {
        "provenance": identity,
        "runs": runs,
        "max_meta_l2": max_meta_l2,
        "shapes": [
            dict(
                op=s[0], m=s[1], n=s[2], k=s[3], **rank(rows, max_meta_l2), samples=rows
            )
            for s, rows in sorted(results.items())
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("cases", type=Path, nargs="+")
    parser.add_argument(
        "--profile", type=Path, help="save a strict Meta profile after measuring"
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--max-meta-l2", type=float, help="opt in to approximate grouped candidates"
    )
    args = parser.parse_args()
    if args.profile and args.max_meta_l2 is not None:
        parser.error("--profile requires strict Meta matching")
    if args.profile and args.profile.resolve() in {p.resolve() for p in args.cases}:
        parser.error("profile path must differ from inputs")
    try:
        report = tune(args.binary, args.cases, args.runs, args.max_meta_l2)
        if args.profile:
            from .profile import save_profile

            save_profile(args.profile, report, args.binary)
        print(json.dumps(report, allow_nan=False))
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.error(str(exc))
