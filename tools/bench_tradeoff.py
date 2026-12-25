"""Report GPU latency speedups and absolute errors across three GEMV modes relative to Meta."""

import argparse
import json
import sys
from pathlib import Path

from .bench_compare import MODES, _as_finite_float, load_report


def _speedup(base_us, mode_us, name):
    return _as_finite_float(base_us / mode_us, name)


def build_tradeoff(report_path):
    """Build per-shape speedup and error summary without cross-mode ranking."""
    report = load_report(report_path)
    entries = report["entries"]

    shapes = []
    for shape in sorted(report["shapes"]):
        m, n, k = shape
        meta = entries[(m, n, k, "meta")]
        mode_rows = []
        for mode in MODES:
            entry = entries[(m, n, k, mode)]
            label = f"shape {shape} mode {mode}"
            mode_rows.append(
                {
                    "mode": mode,
                    "gpu_p50_us": entry["gpu_p50_us"],
                    "gpu_p95_us": entry["gpu_p95_us"],
                    "speedup_gpu_p50_vs_meta": _speedup(
                        meta["gpu_p50_us"],
                        entry["gpu_p50_us"],
                        f"{label} speedup_gpu_p50_vs_meta",
                    ),
                    "speedup_gpu_p95_vs_meta": _speedup(
                        meta["gpu_p95_us"],
                        entry["gpu_p95_us"],
                        f"{label} speedup_gpu_p95_vs_meta",
                    ),
                    "meta_rel_l2": entry["meta_rel_l2"],
                    "meta_max_abs": entry["meta_max_abs"],
                }
            )
        shapes.append({"shape": {"m": m, "n": n, "k": k}, "modes": mode_rows})

    return {"provenance": report["provenance"], "shapes": shapes}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Three-mode JSONL benchmark report")
    args = parser.parse_args(argv)
    try:
        result = build_tradeoff(args.report)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
