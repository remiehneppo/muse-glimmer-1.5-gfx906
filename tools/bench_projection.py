"""Benchmark tools.reference.projection across meta, grouped, and bf16_lut modes."""

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from .checkpoint import REVISION, Checkpoint
from .reference import BASE, load_kernel, projection

MODES = ("meta", "grouped", "bf16_lut")
TOKEN_COUNTS = (1, 10)
DEFAULT_WARMUP = 1
DEFAULT_REPEATS = 9
SEED = 906

TILES = (
    ("q", f"{BASE}layers.0.self_attn.q_proj", 0, 4096),
    ("q", f"{BASE}layers.51.self_attn.q_proj", 0, 4096),
    ("o", f"{BASE}layers.0.self_attn.o_proj", 0, 4096),
    ("o", f"{BASE}layers.51.self_attn.o_proj", 2560, 4096),
    ("down", f"{BASE}layers.0.mlp.down_proj", 0, 4096),
    ("down", f"{BASE}layers.51.mlp.down_proj", 2560, 4096),
)


def load_weights(source, name, first, count):
    return tuple(
        source.rows(name + ".weight_" + key, first, count)
        for key in ("packed", "scale", "offset")
    )


def compare(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError(
            f"output mismatch: {actual.shape}/{actual.dtype} vs "
            f"{expected.shape}/{expected.dtype}"
        )
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("non-finite projection output")
    actual_bits = np.ascontiguousarray(actual).view(np.uint32)
    expected_bits = np.ascontiguousarray(expected).view(np.uint32)
    mismatches = int(np.count_nonzero(actual_bits != expected_bits))
    diff = actual.astype(np.float64) - expected.astype(np.float64)
    ref = expected.astype(np.float64)
    num = float(np.linalg.norm(diff))
    denom = float(np.linalg.norm(ref))
    rel_l2 = (
        0.0 if denom == 0.0 and num == 0.0 else (num / denom if denom != 0.0 else None)
    )
    return {
        "exact_bytes": mismatches == 0,
        "bit_mismatches": mismatches,
        "max_abs": float(np.max(np.abs(diff))),
        "rel_l2": rel_l2,
    }


def stats(samples):
    arr = np.asarray(samples, dtype=np.float64)
    p50, p95 = np.percentile(arr, [50, 95])
    return {
        "p50": float(p50),
        "p95": float(p95),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def bench_case(weights, x, kernel, warmup, repeats):
    packed, scale, offset = weights
    if warmup < 1 or repeats < 1:
        raise ValueError("warmup and repeats must be positive")
    outputs = {
        mode: projection(packed, scale, offset, x, mode, kernel) for mode in MODES
    }
    reference = outputs["meta"]
    lut_check = compare(outputs["bf16_lut"], reference)
    grouped_check = compare(outputs["grouped"], reference)

    for _ in range(warmup - 1):
        for mode in MODES:
            projection(packed, scale, offset, x, mode, kernel)

    samples = {mode: [] for mode in MODES}
    for r in range(repeats):
        shift = r % len(MODES)
        order = MODES[shift:] + MODES[:shift]
        for mode in order:
            start = time.perf_counter()
            out = projection(packed, scale, offset, x, mode, kernel)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            samples[mode].append(elapsed_ms)
            if mode == "bf16_lut":
                check = compare(out, reference)
                if not check["exact_bytes"]:
                    lut_check = check

    timings = {mode: stats(samples[mode]) for mode in MODES}
    meta_p50 = timings["meta"]["p50"]
    speedup = {
        mode: (meta_p50 / timings[mode]["p50"] if timings[mode]["p50"] > 0 else None)
        for mode in MODES
    }
    return {
        "timings_ms": timings,
        "speedup_vs_meta": speedup,
        "lut_vs_meta": lut_check,
        "grouped_vs_meta": grouped_check,
    }


def benchmark(root, kernel=None, warmup=DEFAULT_WARMUP, repeats=DEFAULT_REPEATS):
    if warmup < 1 or repeats < 1:
        raise ValueError("warmup and repeats must be positive")
    source = Checkpoint(root)
    rng = np.random.default_rng(SEED)
    results = []
    for kind, name, first, count in TILES:
        weights = load_weights(source, name, first, count)
        k = weights[0].shape[1] * 2
        for m in TOKEN_COUNTS:
            x = rng.normal(size=(m, k)).astype(np.float32)
            entry = {
                "kind": kind,
                "tensor": name,
                "first": first,
                "rows": count,
                "k": k,
                "m": m,
            }
            entry.update(bench_case(weights, x, kernel, warmup, repeats))
            results.append(entry)

    summary = {}
    for m in TOKEN_COUNTS:
        rows = [item for item in results if item["m"] == m]
        totals = {
            mode: float(sum(item["timings_ms"][mode]["p50"] for item in rows))
            for mode in MODES
        }
        summary[str(m)] = {
            "sum_p50_ms": totals,
            "speedup_vs_meta": {
                mode: (totals["meta"] / totals[mode] if totals[mode] > 0 else None)
                for mode in MODES
            },
        }

    all_exact = all(item["lut_vs_meta"]["exact_bytes"] for item in results)
    return {
        "revision": REVISION,
        "backend": "OpenMP" if kernel is not None else "NumPy",
        "machine": platform.machine(),
        "numpy": np.__version__,
        "environment": {
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "OMP_PLACES",
                "OMP_PROC_BIND",
                "OPENBLAS_NUM_THREADS",
            )
        },
        "modes": list(MODES),
        "token_counts": list(TOKEN_COUNTS),
        "warmup": warmup,
        "repeats": repeats,
        "seed": SEED,
        "all_lut_exact": all_exact,
        "summary": summary,
        "tiles": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--kernel", type=Path)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    args = parser.parse_args()
    kernel = load_kernel(args.kernel) if args.kernel else None
    report = benchmark(args.root, kernel, args.warmup, args.repeats)
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report["all_lut_exact"]:
        raise ValueError("bf16_lut differs from meta")


if __name__ == "__main__":
    main()
