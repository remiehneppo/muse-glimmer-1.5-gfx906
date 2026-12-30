"""Orchestrate pre-implementation verification gates for MI50 optimizations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import mi50_telemetry
from .model_dir import model_dir

FIELD_RE = re.compile(r"^\s*\.([a-z_]+):\s*(.+?)\s*$")

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_ISA_UNITS = ("probe", "unpack", "norm", "swiglu", "gemm", "w4a16", "lm_head", "attention", "kv_q4", "muse_run", "spec_sampling", "bench_dflash_context", "bench_vision")


def occupancy_waves_per_cu(vgpr_count: int) -> int:
    """Estimate gfx906 wave/CU ceiling from VGPR allocation cliffs."""
    if vgpr_count <= 64:
        return 16
    if vgpr_count <= 84:
        return 12
    if vgpr_count <= 128:
        return 8
    return 4


KERNEL_START_RE = re.compile(r"^  - \.[a-z_]+:")


def parse_isa_metadata(text: str, unit: str = "") -> list[dict[str, Any]]:
    """Parse llvm-readelf AMDGPU metadata YAML into per-kernel resource dicts."""
    kernels: list[dict[str, Any]] = []
    cur: dict[str, Any] = {}
    for line in text.splitlines():
        if KERNEL_START_RE.match(line):
            if cur.get("name"):
                kernels.append(cur)
            cur = {"unit": unit}
            line = "    " + line[4:]
        match = FIELD_RE.match(line)
        if not match:
            continue
        key, val = match.group(1), match.group(2)
        if key == "name":
            if cur.get("name"):
                kernels.append(cur)
                cur = {"unit": unit}
            cur["name"] = val
        elif key in (
            "wavefront_size",
            "private_segment_fixed_size",
            "group_segment_fixed_size",
            "vgpr_count",
            "sgpr_count",
            "vgpr_spill_count",
            "sgpr_spill_count",
        ):
            try:
                cur[key] = int(val)
            except ValueError:
                cur[key] = val
        elif key == "uses_dynamic_stack":
            cur[key] = val.lower() == "true"
    if cur.get("name"):
        kernels.append(cur)
    for k in kernels:
        vgpr = k.get("vgpr_count")
        if isinstance(vgpr, int):
            k["max_waves_per_cu_vgpr"] = occupancy_waves_per_cu(vgpr)
    return kernels


def audit_isa_dir(isa_dir: Path, required_units: tuple[str, ...] = ()) -> dict[str, Any]:
    """Validate Wave64 and zero register spill across all .metadata files."""
    files = sorted(isa_dir.glob("*.metadata"))
    if not files:
        raise FileNotFoundError(f"no .metadata files found in {isa_dir}")
    kernels: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []
    found_units = {p.stem for p in files}
    for missing in required_units:
        if missing not in found_units:
            violations.append({"unit": missing, "kernel": "", "reason": f"required unit {missing} missing"})
    for path in files:
        unit = path.stem
        parsed = parse_isa_metadata(path.read_text(encoding="utf-8"), unit=unit)
        if not parsed:
            violations.append({"unit": unit, "kernel": "", "reason": "no kernels parsed"})
            continue
        for k in parsed:
            kernels.append(k)
            wave = k.get("wavefront_size")
            spill = k.get("private_segment_fixed_size")
            vgpr_spill = k.get("vgpr_spill_count")
            sgpr_spill = k.get("sgpr_spill_count")
            dyn_stack = k.get("uses_dynamic_stack")
            if wave != 64:
                violations.append({"unit": unit, "kernel": k["name"], "reason": f"wave={wave}"})
            if spill != 0:
                violations.append({"unit": unit, "kernel": k["name"], "reason": f"spill={spill}"})
            if vgpr_spill is None:
                violations.append({"unit": unit, "kernel": k["name"], "reason": "vgpr_spill_count missing"})
            elif vgpr_spill != 0:
                violations.append({"unit": unit, "kernel": k["name"], "reason": f"vgpr_spill={vgpr_spill}"})
            if sgpr_spill is None:
                violations.append({"unit": unit, "kernel": k["name"], "reason": "sgpr_spill_count missing"})
            elif sgpr_spill > 0:
                allowed = (
                    unit == "gemm" and "small_m_gemmILj16E" in k["name"] and sgpr_spill <= 65
                )
                if not allowed:
                    violations.append({"unit": unit, "kernel": k["name"], "reason": f"sgpr_spill={sgpr_spill}"})
            if dyn_stack is None:
                violations.append({"unit": unit, "kernel": k["name"], "reason": "uses_dynamic_stack missing"})
            elif dyn_stack is True:
                violations.append({"unit": unit, "kernel": k["name"], "reason": "uses_dynamic_stack=true"})
    buckets: dict[str, int] = {"16w": 0, "12w": 0, "8w": 0, "4w": 0}
    for k in kernels:
        w = k.get("max_waves_per_cu_vgpr")
        if w in (16, 12, 8, 4):
            buckets[f"{w}w"] += 1
    return {
        "units": len(files),
        "kernels": len(kernels),
        "occupancy_buckets": buckets,
        "violations": violations,
        "ok": len(violations) == 0,
        "highest_vgpr_kernels": sorted(
            [k for k in kernels if isinstance(k.get("vgpr_count"), int)],
            key=lambda x: x["vgpr_count"],
            reverse=True,
        )[:10],
    }


def _run_step(name: str, cmd: list[str], env: dict[str, str], timeout_s: float = 300.0, cwd: Path | None = None) -> dict[str, Any]:
    try:
        proc = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=timeout_s, cwd=str(cwd) if cwd else None)
    except subprocess.TimeoutExpired:
        return {"name": name, "command": cmd, "returncode": -1, "ok": False, "stdout_tail": "", "stderr_tail": "timed out"}
    return {
        "name": name,
        "command": cmd,
        "returncode": proc.returncode,
        "ok": proc.returncode == 0,
        "stdout_tail": proc.stdout[-2000:],
        "stderr_tail": proc.stderr[-2000:],
    }


def check_sdc_determinism(outputs: list[str]) -> tuple[bool, list[str]]:
    """Verify at least two non-empty loop outputs exist with identical SHA-256."""
    hashes = [hashlib.sha256(o.encode("utf-8")).hexdigest() for o in outputs]
    ok = len(outputs) >= 2 and all(bool(o.strip()) for o in outputs) and len(set(hashes)) == 1
    return ok, hashes


def run_host_profile(build_dir: Path, env: dict[str, str]) -> dict[str, Any]:
    steps = [
        _run_step("ctest", ["ctest", "--test-dir", str(build_dir), "--output-on-failure"], env),
        _run_step("unittest", [sys.executable, "-m", "unittest", "discover", "-v"], env, cwd=REPO_ROOT),
        _run_step("progress", [sys.executable, "-m", "tools.progress", "--check"], env, cwd=REPO_ROOT),
    ]
    return {"profile": "host", "ok": all(s["ok"] for s in steps), "steps": steps}


def run_isa_profile(build_dir: Path, env: dict[str, str]) -> dict[str, Any]:
    isa_dir = build_dir / "isa"
    shell_step = _run_step("check-isa", [str(REPO_ROOT / "tools/check-isa.sh"), str(isa_dir)], env, cwd=REPO_ROOT)
    audit = audit_isa_dir(isa_dir, required_units=EXPECTED_ISA_UNITS) if shell_step["ok"] else {"ok": False, "violations": []}
    return {
        "profile": "isa",
        "ok": shell_step["ok"] and bool(audit["ok"]),
        "steps": [shell_step],
        "isa_audit": audit,
    }


def run_gpu_smoke_profile(build_dir: Path, env: dict[str, str]) -> dict[str, Any]:
    dev = mi50_telemetry.find_mi50_card()
    insp = mi50_telemetry.inspect_device()
    ecc_before = mi50_telemetry.read_ras_snapshot(dev)
    mi50_telemetry.require_clean_ecc(ecc_before)
    steps = [
        _run_step("muse-probe", [str(build_dir / "muse-probe")], env),
        _run_step("muse-lm-head", [str(build_dir / "muse-lm-head")], env),
        _run_step("muse-attn", [str(build_dir / "muse-attn")], env),
        _run_step("muse-kv-q4", [str(build_dir / "muse-kv-q4")], env),
        _run_step("muse-gemm", [str(build_dir / "muse-gemm"), "--check-interleaved"], env),
        _run_step("muse-w4a16", [str(build_dir / "muse-w4a16")], env),
        _run_step("spec-sampling-test", [str(build_dir / "spec-sampling-test")], env),
        _run_step("muse-norm", [str(build_dir / "muse-norm")], env),
        _run_step("muse-swiglu", [str(build_dir / "muse-swiglu")], env),
        _run_step("muse-unpack", [str(build_dir / "muse-unpack")], env),
        _run_step("muse-run --vram-matrix", [str(build_dir / "muse-run"), "--vram-matrix"], env),
    ]
    ecc_after = mi50_telemetry.read_ras_snapshot(dev)
    ecc_delta, ecc_delta_ok = mi50_telemetry.compute_ecc_delta(ecc_before, ecc_after)
    ok = bool(insp["ecc_clean"]) and ecc_delta_ok and all(s["ok"] for s in steps)
    return {
        "profile": "gpu-smoke",
        "ok": ok,
        "telemetry": insp,
        "ecc_before": ecc_before,
        "ecc_after": ecc_after,
        "ecc_delta": ecc_delta,
        "ecc_delta_ok": ecc_delta_ok,
        "steps": steps,
    }


def run_undervolt_sdc_profile(
    build_dir: Path,
    model: Path,
    loops: int,
    max_tokens: int,
    env: dict[str, str],
    timeout_s: float = 300.0,
    adaptive_split_k: bool = False,
) -> dict[str, Any]:
    if loops < 2:
        raise ValueError("undervolt-sdc requires loops >= 2")
    dev = mi50_telemetry.find_mi50_card()
    ecc_before = mi50_telemetry.read_ras_snapshot(dev)
    mi50_telemetry.require_clean_ecc(ecc_before)
    outputs: list[str] = []
    gemm_ok = True
    run_ok = True
    for _ in range(loops):
        try:
            g = subprocess.run([str(build_dir / "muse-gemm"), "--check-interleaved"], env=env, text=True, capture_output=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            gemm_ok = False
            g = None  # type: ignore
        if g is not None and g.returncode != 0:
            gemm_ok = False
        cmd = [
            str(build_dir / "muse-run"),
            "--model", str(model),
            "--capacity", "8192",
            "--chunk", "512",
            "--kv-mode", "q4",
            "--ids", "200000,40,104,324,10733,159276,1556,198",
            "--max-tokens", str(max_tokens),
        ]
        if adaptive_split_k:
            cmd.append("--adaptive-split-k")
        try:
            r = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            run_ok = False
            outputs.append("")
            continue
        if r.returncode != 0:
            run_ok = False
        outputs.append(r.stdout.strip())
    ecc_after = mi50_telemetry.read_ras_snapshot(dev)
    ecc_delta, ecc_ok = mi50_telemetry.compute_ecc_delta(ecc_before, ecc_after)
    det_ok, hashes = check_sdc_determinism(outputs)
    return {
        "profile": "undervolt-sdc",
        "loops": loops,
        "gemm_ok": gemm_ok,
        "run_ok": run_ok,
        "determinism_ok": det_ok,
        "hashes": hashes,
        "ecc_before": ecc_before,
        "ecc_after": ecc_after,
        "ecc_delta": ecc_delta,
        "ecc_ok": ecc_ok,
        "ok": gemm_ok and run_ok and det_ok and ecc_ok,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        choices=("host", "isa", "gpu-smoke", "undervolt-sdc"),
        required=True,
    )
    parser.add_argument("--build-dir", type=Path, default=Path("build-native-hip"))
    parser.add_argument("--model", type=Path, default=model_dir() / "glimmer-target.mi50")
    parser.add_argument("--loops", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--adaptive-split-k", action="store_true")
    parser.add_argument("--timeout-s", type=float, default=300.0)
    args = parser.parse_args(argv)

    env = dict(os.environ)
    env.pop("HSA_OVERRIDE_GFX_VERSION", None)

    try:
        if args.profile == "host":
            report = run_host_profile(args.build_dir, env)
        elif args.profile == "isa":
            report = run_isa_profile(args.build_dir, env)
        elif args.profile == "gpu-smoke":
            report = run_gpu_smoke_profile(args.build_dir, env)
        else:
            report = run_undervolt_sdc_profile(
                args.build_dir, args.model, args.loops, args.max_tokens, env, timeout_s=args.timeout_s, adaptive_split_k=args.adaptive_split_k
            )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        report = {"profile": args.profile, "ok": False, "error": str(exc)}
        text = json.dumps(report, indent=2)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 1

    text = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
