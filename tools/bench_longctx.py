"""Cold whole-prompt and optional warm-append measurements on one MI50."""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

from .bench_p14 import measure
from .mi50_telemetry import find_mi50_card


def prompt(length):
    return [200000] + [200 + (j * 7 + j // 193) % 1000 for j in range(length - 1)]


def load_ids(path, length):
    if not path:
        return prompt(length)
    ids = json.loads(path.read_text())
    if isinstance(ids, dict):
        ids = ids["ids"]
    if (
        not isinstance(ids, list)
        or len(ids) < length
        or any(type(x) is not int or not 0 <= x < 202048 for x in ids[:length])
    ):
        raise ValueError(f"need at least {length} valid token IDs")
    return ids[:length]


def digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def requests(ids, length, tokens, append, cache_replay):
    # A single output leaves the resident prefix exactly at the prompt end.
    yield "cold", ids[:length], 1 if append else tokens, "a", True
    if not append:
        return
    full = ids[: length + append]
    yield "append", full, tokens, "a", False
    if cache_replay:
        # Edit only the last token. Switching to a disjoint prompt then
        # returning exercises checkpoint/radix restore or full recomputation.
        edited = full[:-1] + [(full[-1] + 1) % 200000]
        yield "edit", edited, tokens, "a", False
        yield "switch", [(ids[0] + 1) % 200000] + ids[1 : min(length, 512)], 1, "b", True
        yield "restore", edited, tokens, "a", False


def run(cmd, lengths, runs, tokens, ids, append, cache_replay=False):
    rows = []
    env = os.environ.copy()
    env.pop("HSA_OVERRIDE_GFX_VERSION", None)
    device = find_mi50_card()
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env
    ) as proc:
        # Do not charge model loading or HIP initialization to the first request.
        measure(proc, {"ids": [42], "temp": 0, "max_tokens": 1, "reset": True}, device)
        for length in lengths:
            for r in range(runs):
                for phase, prompt_ids, count, session, reset in requests(
                    ids, length, tokens, append, cache_replay
                ):
                    req = {
                        "ids": prompt_ids,
                        "max_tokens": count,
                        "session_id": session,
                        "reset": reset,
                        "request_id": f"{phase}-{length}-{r}",
                    }
                    row = measure(proc, dict(req, temp=0), device)
                    elapsed = row["task_ms"]
                    out = row.pop("out_ids", [])
                    if (
                        not out
                        or len(out) != row.get("generated_tokens")
                        or (phase == "cold" and row.get("prefill_tokens_run") != length)
                    ):
                        raise RuntimeError(f"unexpected reply at {length}: {row}")
                    row.update(
                        length=length,
                        run=r,
                        phase=phase,
                        wall_ms=elapsed,
                        prompt_sha256=digest(req["ids"]),
                        ids_sha=digest(out),
                        n_out=len(out),
                    )
                    if phase == "edit":
                        edited_output = out
                    if phase == "restore":
                        row["restore_exact"] = out == edited_output
                    rows.append(row)
                    print(json.dumps(row), file=sys.stderr, flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("muse-run failed")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="build-native-hip/muse-run")
    ap.add_argument("--base", help="alternate this binary with --binary, one resident at a time")
    ap.add_argument("--base-arg", action="append", default=[], help="one baseline-only argument")
    ap.add_argument("--new-arg", action="append", default=[], help="one candidate-only argument")
    ap.add_argument(
        "--cache-replay", action="store_true", help="edit, switch session, restore after append"
    )
    ap.add_argument("--model", default=".local/glimmer-target.mi50")
    ap.add_argument("--lengths", type=int, nargs="+", default=[8192, 32768, 131072])
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=129)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--schedule", choices=["fixed", "adaptive"], default="adaptive")
    ap.add_argument("--ids", type=Path, help="JSON token array or object with ids")
    ap.add_argument("--append", type=int, default=0, help="measure warm suffix after one cold token")
    ap.add_argument("--out", type=Path)
    ap.add_argument("extra", nargs="*", help="extra muse-run flags after --")
    a = ap.parse_args()
    if min(*a.lengths, a.tokens, a.runs, a.chunk) < 1 or a.append < 0:
        ap.error("invalid benchmark dimensions")
    if a.cache_replay and not a.append:
        ap.error("--cache-replay requires a positive --append")
    if a.base_arg and not a.base:
        ap.error("--base-arg requires --base")
    flags = set(a.extra + a.new_arg + a.base_arg)
    if flags & {"--capacity", "--model", "--chunk", "--adaptive-split-k"}:
        ap.error("set model, chunk and schedule via benchmark options")
    length = max(a.lengths) + a.append
    capacity = max(a.chunk, length + a.tokens)
    if capacity > 1 << 20 or a.chunk > 1024:
        ap.error("context or chunk exceeds engine limit")
    if "--sparse-prefill" in flags and (capacity > 262144 or a.chunk > 512 or a.schedule != "adaptive"):
        ap.error("sparse needs adaptive Q4, capacity <= 262144 including output, chunk <= 512")
    if a.schedule == "fixed" and flags & {"--inv-shift", "--inv-compact"}:
        ap.error("invariant segment options require --schedule adaptive")
    ids = load_ids(a.ids, length)
    cmd = [
        a.binary,
        "--model",
        a.model,
        "--capacity",
        str(capacity),
        "--chunk",
        str(a.chunk),
        "--serve",
        "--warmup",
    ]
    if a.schedule == "adaptive":
        cmd.append("--adaptive-split-k")
    cmd.extend(a.extra)
    base_cmd = [a.base, *cmd[1:], *a.base_arg]
    cmd.extend(a.new_arg)
    options = {"cache_replay": True} if a.cache_replay else {}
    report = {
        "binary": a.binary,
        "binary_sha256": hashlib.sha256(Path(a.binary).read_bytes()).hexdigest(),
        "command": cmd,
        "extra": a.extra,
        "prompt_sha256": digest(ids),
        "source": str(a.ids or "synthetic"),
        "tokens": a.tokens,
        "append": a.append,
    }
    if a.base:
        report["base"] = a.base
        report["base_command"] = base_cmd
        report["base_sha256"] = hashlib.sha256(Path(a.base).read_bytes()).hexdigest()
        rows = []
        for r in range(a.runs):
            order = ("base", "new") if r % 2 == 0 else ("new", "base")
            for tag in order:
                command = base_cmd if tag == "base" else cmd
                for row in run(command, a.lengths, 1, a.tokens, ids, a.append, **options):
                    row.update(build=tag, run=r)
                    rows.append(row)
    else:
        rows = run(cmd, a.lengths, a.runs, a.tokens, ids, a.append, **options)
    summary = {}
    for row in rows:
        key = str(row["length"]) + ("-" + row["phase"] if row["phase"] != "cold" else "")
        if a.base:
            key += "-" + row["build"]
        summary.setdefault(key, []).append(row)
    for key, sel in summary.items():
        summary[key] = {
            **{
                f"{k}_median": statistics.median(r[k] for r in sel)
                for k in (
                    "prefill_tok_s",
                    "decode_tok_s",
                    "ttft_ms",
                    "wall_ms",
                    "peak_vram_mib",
                    "prefill_tokens_run",
                    "decode_p50_ms",
                    "decode_p95_ms",
                    "power_w",
                    "output_tok_j",
                    "save_ms",
                    "restore_ms",
                    "suffix_ms",
                    "cached_tokens",
                )
                if all(r.get(k) is not None for r in sel)
            },
            "ids_sha": sorted({r["ids_sha"] for r in sel}),
        }
    if a.base:
        report["greedy_exact"] = all(
            len(row["ids_sha"]) == 1 and row["ids_sha"] == summary[key[:-3] + "base"]["ids_sha"]
            for key, row in summary.items()
            if key.endswith("-new")
        )
    if a.cache_replay:
        report["restore_exact"] = all(r["restore_exact"] for r in rows if r["phase"] == "restore")
    report.update(summary=summary, rows=rows)
    if a.out:
        a.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
