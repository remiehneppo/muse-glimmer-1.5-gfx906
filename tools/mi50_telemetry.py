"""Read-only sysfs telemetry sampler for AMD Instinct MI50 (gfx906).

Samples clocks, power, voltage, temperatures, busy percentages, and RAS ECC
error counters at a fixed interval while running a target command.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

MI50_VENDOR = "0x1002"
MI50_DEVICE = "0x66a0"
DPM_RE = re.compile(r"^\s*(\d+):\s*(\d+)\s*[Mm][Hh][Zz]\s*(\*)?\s*$")
RAS_RE = re.compile(r"^\s*(ue|ce)\s*:\s*(\d+)\s*$", re.IGNORECASE)


class EccError(RuntimeError):
    """Raised when RAS ECC counters are missing, incomplete, or nonzero."""
    pass


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _read_int(path: Path) -> int | None:
    raw = _read_text(path)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def parse_dpm_table(text: str | None) -> tuple[list[dict[str, Any]], int | None]:
    """Parse sysfs pp_dpm_* content into entries and the active MHz."""
    if not text:
        return [], None
    entries: list[dict[str, Any]] = []
    active_mhz: int | None = None
    for line in text.splitlines():
        match = DPM_RE.match(line)
        if not match:
            continue
        level = int(match.group(1))
        mhz = int(match.group(2))
        active = bool(match.group(3))
        entries.append({"level": level, "mhz": mhz, "active": active})
        if active:
            active_mhz = mhz
    return entries, active_mhz


def parse_ras_counts(text: str | None) -> dict[str, int]:
    """Parse sysfs ras/*_err_count content into {'ue': int, 'ce': int}."""
    counts: dict[str, int] = {}
    if not text:
        return counts
    for line in text.splitlines():
        match = RAS_RE.match(line)
        if match:
            counts[match.group(1).lower()] = int(match.group(2))
    return counts


def find_mi50_card(sysfs_root: Path = Path("/sys/class/drm"), card: str | None = None, allow_fallback: bool = False) -> Path:
    """Locate the MI50 DRM device directory under sysfs_root."""
    if card is not None:
        candidate = Path(card)
        if not candidate.is_absolute():
            if not re.fullmatch(r"card[0-9]+", card):
                raise ValueError(f"invalid DRM card name: {card!r}")
            candidate = sysfs_root / card / "device"
        if not candidate.exists():
            raise FileNotFoundError(f"card device directory not found: {candidate}")
        if not allow_fallback:
            vendor = (_read_text(candidate / "vendor") or "").lower()
            device = (_read_text(candidate / "device") or "").lower()
            if vendor != MI50_VENDOR or device != MI50_DEVICE:
                raise RuntimeError(
                    f"card at {candidate} is not an AMD Instinct MI50 ({MI50_VENDOR}:{MI50_DEVICE})"
                )
        return candidate

    candidates = sorted(sysfs_root.glob("card*/device"))
    for dev in candidates:
        vendor = (_read_text(dev / "vendor") or "").lower()
        device = (_read_text(dev / "device") or "").lower()
        if vendor == MI50_VENDOR and device == MI50_DEVICE:
            return dev
    for dev in candidates:
        if (dev / "pp_dpm_sclk").exists():
            if not allow_fallback:
                break
            return dev
    raise FileNotFoundError("no AMD Instinct MI50 (0x1002:0x66a0) found")


def _find_hwmon(dev: Path) -> Path | None:
    hwmon_dir = dev / "hwmon"
    if not hwmon_dir.is_dir():
        return None
    dirs = sorted(hwmon_dir.glob("hwmon*"))
    return dirs[0] if dirs else None


def read_ras_snapshot(dev: Path) -> dict[str, dict[str, int]]:
    """Read all available ras/*_err_count files."""
    ras_dir = dev / "ras"
    result: dict[str, dict[str, int]] = {}
    if not ras_dir.is_dir():
        return result
    for entry in sorted(ras_dir.glob("*_err_count")):
        result[entry.name] = parse_ras_counts(_read_text(entry))
    return result


def ecc_complete(snapshot: dict[str, dict[str, int]]) -> bool:
    return bool(snapshot) and all(set(counts) == {"ce", "ue"} for counts in snapshot.values())


def ecc_clean(snapshot: dict[str, dict[str, int]]) -> bool:
    return ecc_complete(snapshot) and all(
        value == 0 for counts in snapshot.values() for value in counts.values()
    )


def read_bad_pages(dev: Path) -> list[str]:
    """Read ras/gpu_vram_bad_pages, returning non-empty stripped lines."""
    path = dev / "ras" / "gpu_vram_bad_pages"
    if not path.exists():
        return []
    text = _read_text(path)
    if not text:
        return []
    return [line.strip() for line in text.splitlines() if line.strip()]


def require_clean_ecc(snapshot: dict[str, dict[str, int]]) -> None:
    if not ecc_clean(snapshot):
        raise EccError(f"missing, incomplete or nonzero RAS ECC counters: {snapshot}")


def compute_ecc_delta(
    before: dict[str, dict[str, int]], after: dict[str, dict[str, int]]
) -> tuple[dict[str, dict[str, int]], bool]:
    """Report deltas, accepting only two complete, clean snapshots."""
    delta: dict[str, dict[str, int]] = {}
    if not ecc_complete(before) or not ecc_complete(after) or before.keys() != after.keys():
        return delta, False
    ok = ecc_clean(before) and ecc_clean(after)
    keys = sorted(set(before) | set(after))
    for key in keys:
        b = before.get(key, {})
        a = after.get(key, {})
        sub: dict[str, int] = {}
        for kind in sorted(set(b) | set(a)):
            diff = a[kind] - b[kind]
            sub[kind] = diff
            if diff != 0:
                ok = False
        delta[key] = sub
    return delta, ok


def _read_temps_c(hwmon: Path | None) -> dict[str, float]:
    temps: dict[str, float] = {}
    if hwmon is None:
        return temps
    for idx in (1, 2, 3):
        val = _read_int(hwmon / f"temp{idx}_input")
        if val is None:
            continue
        label = _read_text(hwmon / f"temp{idx}_label") or f"temp{idx}"
        temps[label] = val / 1000.0
    return temps


def sample_device(dev: Path) -> dict[str, Any]:
    """Collect a single non-blocking telemetry sample."""
    hwmon = _find_hwmon(dev)
    _, sclk_dpm = parse_dpm_table(_read_text(dev / "pp_dpm_sclk"))
    _, mclk_dpm = parse_dpm_table(_read_text(dev / "pp_dpm_mclk"))
    _, fclk_dpm = parse_dpm_table(_read_text(dev / "pp_dpm_fclk"))

    sclk_mhz = float(sclk_dpm) if sclk_dpm is not None else None
    mclk_mhz = float(mclk_dpm) if mclk_dpm is not None else None
    power_w: float | None = None
    power_cap_w: float | None = None
    vddgfx_mv: float | None = None
    power_source: str | None = None

    if hwmon is not None:
        freq1 = _read_int(hwmon / "freq1_input")
        freq2 = _read_int(hwmon / "freq2_input")
        if freq1 is not None:
            sclk_mhz = freq1 / 1e6
        if freq2 is not None:
            mclk_mhz = freq2 / 1e6

        for candidate in ("power1_input", "power1_average"):
            pw = _read_int(hwmon / candidate)
            if pw is not None:
                power_w = pw / 1e6
                power_source = candidate
                break
        cap = _read_int(hwmon / "power1_cap")
        if cap is not None:
            power_cap_w = cap / 1e6
        vdd = _read_int(hwmon / "in0_input")
        if vdd is not None:
            vddgfx_mv = float(vdd)

    temps = _read_temps_c(hwmon)
    return {
        "t": time.monotonic(),
        "sclk_mhz": sclk_mhz,
        "mclk_mhz": mclk_mhz,
        "fclk_mhz": float(fclk_dpm) if fclk_dpm is not None else None,
        "power_w": power_w,
        "power_source": power_source,
        "power_cap_w": power_cap_w,
        "vddgfx_mv": vddgfx_mv,
        "temps_c": temps,
        "gpu_busy_pct": _read_int(dev / "gpu_busy_percent"),
        "mem_busy_pct": _read_int(dev / "mem_busy_percent"),
    }


def inspect_device(sysfs_root: Path = Path("/sys/class/drm"), card: str | None = None) -> dict[str, Any]:
    """Return a full read-only snapshot of MI50 clocks, power, temps, and ECC."""
    dev = find_mi50_card(sysfs_root=sysfs_root, card=card)
    sclk_tbl, sclk_act = parse_dpm_table(_read_text(dev / "pp_dpm_sclk"))
    mclk_tbl, mclk_act = parse_dpm_table(_read_text(dev / "pp_dpm_mclk"))
    fclk_tbl, fclk_act = parse_dpm_table(_read_text(dev / "pp_dpm_fclk"))
    snap = sample_device(dev)
    ecc = read_ras_snapshot(dev)
    bad_pages = read_bad_pages(dev)
    ecc_available = ecc_complete(ecc)
    return {
        "device_path": str(dev),
        "vendor": _read_text(dev / "vendor"),
        "device": _read_text(dev / "device"),
        "vbios_version": _read_text(dev / "vbios_version"),
        "power_cap_w": snap["power_cap_w"],
        "power_source": snap["power_source"],
        "power_w": snap["power_w"],
        "vddgfx_mv": snap["vddgfx_mv"],
        "temps_c": snap["temps_c"],
        "gpu_busy_pct": snap["gpu_busy_pct"],
        "mem_busy_pct": snap["mem_busy_pct"],
        "active_mhz": {"sclk": sclk_act, "mclk": mclk_act, "fclk": fclk_act},
        "dpm_tables": {"sclk": sclk_tbl, "mclk": mclk_tbl, "fclk": fclk_tbl},
        "pp_od_clk_voltage_present": (dev / "pp_od_clk_voltage").exists(),
        "ecc": ecc,
        "ecc_available": ecc_available,
        "ecc_clean": ecc_clean(ecc),
        "bad_pages": bad_pages,
        "bad_pages_count": len(bad_pages),
    }


def _stat_vals(samples: list[dict[str, Any]], key: str) -> list[float]:
    return [float(s[key]) for s in samples if s.get(key) is not None]


def summarize_samples(
    samples: list[dict[str, Any]],
    duration_s: float,
    ecc_before: dict[str, dict[str, int]],
    ecc_after: dict[str, dict[str, int]],
    tokens: int | None = None,
) -> dict[str, Any]:
    """Aggregate sampled telemetry into clock, power, energy, and ECC metrics."""
    powers = _stat_vals(samples, "power_w")
    sclks = _stat_vals(samples, "sclk_mhz")
    mclks = _stat_vals(samples, "mclk_mhz")
    fclks = _stat_vals(samples, "fclk_mhz")
    vdds = _stat_vals(samples, "vddgfx_mv")
    junctions = [
        float(s["temps_c"]["junction"])
        for s in samples
        if "junction" in (s.get("temps_c") or {})
    ]
    power_mean = statistics.fmean(powers) if powers else None
    power_max = max(powers) if powers else None
    energy_j = (power_mean * duration_s) if power_mean is not None else None
    j_per_tok = None
    tok_per_j = None
    if tokens and tokens > 0 and energy_j is not None:
        j_per_tok = energy_j / float(tokens)
        tok_per_j = (float(tokens) / energy_j) if energy_j > 0.0 else None

    ecc_delta, ecc_ok = compute_ecc_delta(ecc_before, ecc_after)
    return {
        "duration_s": round(duration_s, 6),
        "samples": len(samples),
        "power_mean_w": round(power_mean, 3) if power_mean is not None else None,
        "power_max_w": round(power_max, 3) if power_max is not None else None,
        "energy_j": round(energy_j, 4) if energy_j is not None else None,
        "tokens": tokens,
        "j_per_tok": round(j_per_tok, 6) if j_per_tok is not None else None,
        "tok_per_j": round(tok_per_j, 6) if tok_per_j is not None else None,
        "sclk_p50_mhz": round(statistics.median(sclks), 2) if sclks else None,
        "sclk_min_mhz": round(min(sclks), 2) if sclks else None,
        "sclk_max_mhz": round(max(sclks), 2) if sclks else None,
        "mclk_p50_mhz": round(statistics.median(mclks), 2) if mclks else None,
        "fclk_p50_mhz": round(statistics.median(fclks), 2) if fclks else None,
        "vddgfx_p50_mv": round(statistics.median(vdds), 2) if vdds else None,
        "junction_max_c": round(max(junctions), 2) if junctions else None,
        "ecc_before": ecc_before,
        "ecc_after": ecc_after,
        "ecc_delta": ecc_delta,
        "ecc_ok": ecc_ok,
    }


def run_with_telemetry(
    cmd: list[str],
    interval_ms: float = 20.0,
    tokens: int | None = None,
    sysfs_root: Path = Path("/sys/class/drm"),
    card: str | None = None,
    env: dict[str, str] | None = None,
    check_ecc: bool = True,
    timeout_s: float | None = None,
) -> tuple[subprocess.CompletedProcess[str], dict[str, Any]]:
    """Execute cmd while polling MI50 sysfs telemetry in a background thread."""
    dev = find_mi50_card(sysfs_root=sysfs_root, card=card)
    ecc_before = read_ras_snapshot(dev)
    if check_ecc:
        require_clean_ecc(ecc_before)
    samples: list[dict[str, Any]] = []
    stop_event = threading.Event()
    interval_s = max(0.005, interval_ms / 1000.0)

    def _poll() -> None:
        while not stop_event.is_set():
            samples.append(sample_device(dev))
            stop_event.wait(interval_s)

    thread = threading.Thread(target=_poll, daemon=True)
    run_env = dict(os.environ if env is None else env)
    run_env.pop("HSA_OVERRIDE_GFX_VERSION", None)
    t0 = time.monotonic()
    thread.start()
    try:
        proc = subprocess.run(cmd, env=run_env, text=True, capture_output=True, check=False, timeout=timeout_s)
    finally:
        duration_s = time.monotonic() - t0
        stop_event.set()
        thread.join(timeout=2.0)
    if not samples:
        samples.append(sample_device(dev))
    ecc_after = read_ras_snapshot(dev)
    summary = summarize_samples(samples, duration_s, ecc_before, ecc_after, tokens=tokens)
    summary["command"] = cmd
    summary["returncode"] = proc.returncode
    if check_ecc and not summary["ecc_ok"]:
        summary["error"] = "incomplete or nonzero RAS ECC counters"
    return proc, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sysfs-root", type=Path, default=Path("/sys/class/drm"))
    parser.add_argument("--card", default=None, help="DRM card name (e.g. card0) or device path")
    parser.add_argument("--inspect", action="store_true", help="print read-only telemetry snapshot")
    parser.add_argument("--require-clean-ecc", action="store_true")
    parser.add_argument("--interval-ms", type=float, default=20.0)
    parser.add_argument("--tokens", type=int, default=None, help="token count for J/tok and tok/J")
    parser.add_argument("--out", type=Path, default=None, help="optional JSON output path")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="command after --")
    args = parser.parse_args(argv)

    try:
        if args.inspect:
            report = inspect_device(sysfs_root=args.sysfs_root, card=args.card)
            text = json.dumps(report, indent=2)
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(text + "\n", encoding="utf-8")
            print(text)
            if args.require_clean_ecc and (not report["ecc_available"] or not report["ecc_clean"]):
                return 2
            return 0

        cmd = list(args.cmd)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            parser.error("provide --inspect or a command after --")

        proc, summary = run_with_telemetry(
            cmd,
            interval_ms=args.interval_ms,
            tokens=args.tokens,
            sysfs_root=args.sysfs_root,
            card=args.card,
        )
        text = json.dumps(summary, indent=2)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n", encoding="utf-8")
        print(text)
        if not summary["ecc_ok"]:
            sys.stderr.write("mi50_telemetry: missing or nonzero ECC counters\n")
            return 2
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr)
            return proc.returncode
        return 0
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        err_payload = {"ok": False, "error": str(exc)}
        text = json.dumps(err_payload, indent=2)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 2 if isinstance(exc, EccError) else 1


if __name__ == "__main__":
    raise SystemExit(main())
