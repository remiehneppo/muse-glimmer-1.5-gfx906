"""Capture fresh MI50 baselines on HEAD for DFlash-2 (Q4), LoRA, and startup."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from . import mi50_telemetry

DEFAULT_PROMPTS = {
    "vi": [200000, 135407, 45404, 2830, 12077, 7399, 2469, 25794, 30309, 26],
    "en": [200000, 40, 104, 324, 10733, 159276, 1556, 198],
    "py": [200000, 1251, 5357, 2595, 1960, 277, 677, 831, 3721, 220, 30],
}


def compute_dflash_summary(row: dict[str, Any]) -> dict[str, Any]:
    """Compute speedup relative to same-session standalone decode."""
    base_tps = float(row["standalone"]["decode_tok_s"])
    out: dict[str, Any] = {"standalone_tok_s": base_tps}
    for key in ("dflash_16", "dflash_8", "dflash_adaptive"):
        item = row.get(key)
        if not item:
            continue
        tps = float(item["decode_tok_s"])
        out[key] = {
            "decode_tok_s": tps,
            "speedup": round(tps / base_tps, 4) if base_tps > 0 else None,
            "accept_rate": item.get("accept_rate"),
            "greedy_exact_match": bool(item.get("greedy_exact_match")),
            "draft_fwd_ms": item.get("draft_fwd_ms"),
            "draft_head_ms": item.get("draft_head_ms"),
            "target_verify_ms": item.get("target_verify_ms"),
        }
    return out


def compute_lora_summary(row: dict[str, Any]) -> dict[str, Any]:
    """Compute LoRA latency and throughput overhead relative to same-session off."""
    runs = row.get("runs", [])
    off = next((r for r in runs if r.get("adapter") == "off"), None)
    if off is None:
        raise ValueError("missing 'off' baseline run in LoRA output")
    base_tps = float(off["decode_tok_s"])
    base_ms = (1000.0 / base_tps) if base_tps > 0 else 0.0
    adapters: dict[str, Any] = {}
    for run in runs:
        name = run["adapter"]
        tps = float(run["decode_tok_s"])
        ms = (1000.0 / tps) if tps > 0 else 0.0
        overhead_ms = ms - base_ms
        overhead_pct = ((overhead_ms / base_ms) * 100.0) if base_ms > 0 else None
        adapters[name] = {
            "rank": run.get("rank"),
            "decode_tok_s": tps,
            "decode_ms_est": round(ms, 3),
            "overhead_ms": round(overhead_ms, 3),
            "overhead_pct": round(overhead_pct, 2) if overhead_pct is not None else None,
            "adapter_vram_mib": run.get("adapter_vram_mib"),
        }
    return {"off_tok_s": base_tps, "adapters": adapters}


def _git_head() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"], text=True, capture_output=True, check=True
        )
        return res.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def _run_json(cmd: list[str], env: dict[str, str], stdin: str | None = None) -> dict[str, Any]:
    res = subprocess.run(
        cmd, env=env, input=stdin, text=True, capture_output=True, check=True
    )
    return json.loads(res.stdout.strip().splitlines()[-1])


def _run_dflash_suite(args: argparse.Namespace, env: dict[str, str]) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for schedule_name, extra in (("fixed", []), ("adaptive", ["--adaptive-split-k"])):
        sched_res: dict[str, Any] = {}
        for pname, ids in DEFAULT_PROMPTS.items():
            cmd = [
                str(args.binary),
                "--model",
                str(args.model),
                "--assistant",
                str(args.assistant),
                "--kv-mode",
                args.kv_mode,
                "--capacity",
                str(args.capacity),
                "--chunk",
                str(args.chunk),
                "--ids",
                ",".join(map(str, ids)),
                "--max-tokens",
                str(args.max_tokens),
                "--bench-dflash",
                *extra,
            ]
            row = _run_json(cmd, env)
            sched_res[pname] = {"raw": row, "summary": compute_dflash_summary(row)}
        results[schedule_name] = sched_res
    return results


def _run_lora_suite(args: argparse.Namespace, env: dict[str, str]) -> dict[str, Any]:
    cmd = [
        str(args.binary),
        "--model",
        str(args.model),
        "--adapters-dir",
        str(args.adapters_dir),
        "--kv-mode",
        args.kv_mode,
        "--capacity",
        str(args.capacity),
        "--chunk",
        str(args.chunk),
        "--ids",
        ",".join(map(str, DEFAULT_PROMPTS["py"])),
        "--max-tokens",
        str(args.max_tokens),
        "--adapter-strength",
        str(args.strength),
        "--warmup",
        "--bench-lora",
    ]
    row = _run_json(cmd, env)
    return {"raw": row, "summary": compute_lora_summary(row)}


def _run_startup_suite(args: argparse.Namespace, env: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    cases = [("warm_no_sha", []), ("warm_sha", ["--verify-sha"])]
    if args.cold:
        cases.append(("cold_no_sha", ["--cold"]))
    for label, flags in cases:
        cmd = [
            "python3",
            "tools/bench_load.py",
            "--model",
            str(args.model),
            "--candidate",
            str(args.binary),
            "--breakdown",
            "--summary",
            "--runs",
            str(args.startup_runs),
            *flags,
        ]
        res = subprocess.run(cmd, env=env, text=True, capture_output=True, check=True)
        lines = [json.loads(line) for line in res.stdout.strip().splitlines() if line.strip()]
        out[label] = lines
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("dflash", "lora", "startup", "all"), default="all")
    parser.add_argument("--binary", type=Path, default=Path("build-native-hip/muse-run"))
    parser.add_argument("--model", type=Path, default=Path(".local/glimmer-target.mi50"))
    parser.add_argument("--assistant", type=Path, default=Path(".local/glimmer-assistant.mi50"))
    parser.add_argument("--adapters-dir", type=Path, default=Path(".local/adapters"))
    parser.add_argument("--kv-mode", choices=("q4", "fp16"), default="q4")
    parser.add_argument("--capacity", type=int, default=8192)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--strength", type=float, default=0.75)
    parser.add_argument("--startup-runs", type=int, default=1)
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    env = dict(os.environ)
    env.pop("HSA_OVERRIDE_GFX_VERSION", None)
    telemetry = None
    try:
        telemetry = mi50_telemetry.inspect_device()
    except OSError:
        telemetry = None

    report: dict[str, Any] = {
        "commit": _git_head(),
        "kv_mode": args.kv_mode,
        "telemetry": telemetry,
        "suites": {},
    }
    if args.suite in ("dflash", "all"):
        report["suites"]["dflash"] = _run_dflash_suite(args, env)
    if args.suite in ("lora", "all"):
        report["suites"]["lora"] = _run_lora_suite(args, env)
    if args.suite in ("startup", "all"):
        report["suites"]["startup"] = _run_startup_suite(args, env)

    text = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
