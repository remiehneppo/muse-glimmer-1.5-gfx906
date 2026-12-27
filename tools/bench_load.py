"""Measure MI50 startup in fresh processes. Cold runs evict only the model file."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
from pathlib import Path
from typing import Any

PHASE_KEYS = (
    "open_ms",
    "read_ms",
    "sha256_ms",
    "h2d_ms",
    "norms_ms",
    "verify_rb_ms",
    "repack_ms",
    "total_ms",
)
TARGET_REPACK_BYTES = 14_364_768_256.0  # Approximate repacked projection footprint on v1


def compute_phase_rates(startup: dict[str, Any]) -> dict[str, float | None]:
    """Compute effective decimal GB/s for startup phases with meaningful byte counts."""
    wbytes = float(startup.get("weight_bytes") or 0)
    gb = wbytes / 1e9

    def rate(ms_key: str, data_gb: float) -> float | None:
        ms = float(startup.get(ms_key) or 0.0)
        if ms <= 0.0 or data_gb <= 0.0:
            return None
        return round(data_gb / (ms / 1000.0), 2)

    return {
        "read_gb_s": rate("read_ms", gb),
        "sha256_gb_s": rate("sha256_ms", gb) if startup.get("verify_sha") else None,
        "h2d_gb_s": rate("h2d_ms", gb),
        "repack_gb_s": rate("repack_ms", (2.0 * min(wbytes, TARGET_REPACK_BYTES)) / 1e9),
        "total_gb_s": rate("total_ms", gb),
    }


def summarize_breakdown(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate median per-phase times, rates, and top bottleneck across trials."""
    by_build: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if "startup" not in row:
            continue
        by_build.setdefault(row["build"], []).append(row["startup"])

    summary: dict[str, Any] = {}
    for label, items in by_build.items():
        medians: dict[str, float] = {}
        for key in PHASE_KEYS:
            vals = [float(it.get(key) or 0.0) for it in items]
            medians[key] = round(statistics.median(vals), 2)
        medians["weight_bytes"] = int(items[0].get("weight_bytes") or 0)
        medians["tensor_count"] = int(items[0].get("tensor_count") or 0)
        medians["verify_sha"] = bool(items[0].get("verify_sha"))
        rates = compute_phase_rates(medians)
        phase_only = {k: medians[k] for k in PHASE_KEYS if k != "total_ms"}
        top_phase = max(phase_only, key=phase_only.get) if phase_only else None
        summary[label] = {
            "runs": len(items),
            "median_ms": medians,
            "rates": rates,
            "top_bottleneck": top_phase,
        }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=Path(".local/glimmer-target.mi50")
    )
    parser.add_argument("--baseline")
    parser.add_argument("--candidate", default="build-native-hip/muse-run")
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument(
        "--cold",
        action="store_true",
        help="request file cache eviction before each run",
    )
    parser.add_argument(
        "--breakdown",
        action="store_true",
        help="pass --startup-breakdown to muse-run and include per-phase timings",
    )
    parser.add_argument(
        "--verify-sha",
        action="store_true",
        help="pass --verify-sha to muse-run to measure SHA-256 cost",
    )
    parser.add_argument(
        "--direct-io",
        action="store_true",
        help="pass --direct-io (O_DIRECT) to muse-run to bypass page cache",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="emit a final JSON summary line with medians, GB/s rates, and top bottleneck",
    )
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be positive")
    builds = {"candidate": args.candidate}
    if args.baseline:
        builds["baseline"] = args.baseline
    env = os.environ.copy()
    env.pop("HSA_OVERRIDE_GFX_VERSION", None)
    expected = None
    records: list[dict[str, Any]] = []
    for trial in range(args.runs):
        for label in reversed(builds) if trial % 2 else builds:
            if args.cold:
                with args.model.open("rb") as file:
                    os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            cmd = [builds[label], "--model", str(args.model), "--chunk", "512", "--serve"]
            if args.breakdown:
                cmd.append("--startup-breakdown")
            if args.verify_sha:
                cmd.append("--verify-sha")
            if args.direct_io:
                cmd.append("--direct-io")
            result = subprocess.run(
                cmd,
                env=env,
                input='{"ids":[200000,101],"max_tokens":1}\n',
                text=True,
                stdout=subprocess.PIPE,
                check=True,
            )
            row = json.loads(result.stdout)
            ids = row["out_ids"]
            if len(ids) != 1 or (expected is not None and ids != expected):
                raise ValueError(f"unexpected output from {label}: {ids}")
            expected = ids
            record: dict[str, Any] = {
                "trial": trial,
                "build": label,
                "cold": args.cold,
                "direct_io": args.direct_io,
                "cold_start_ms": row["cold_start_ms"],
                "out_ids": ids,
            }
            if args.breakdown and "startup" in row:
                record["startup"] = row["startup"]
                record["rates"] = compute_phase_rates(row["startup"])
            records.append(record)
            print(json.dumps(record), flush=True)
    if args.summary and args.breakdown:
        print(json.dumps({"summary": summarize_breakdown(records)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
