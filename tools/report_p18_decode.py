"""Join MI50 decode traces to TCC counters and validate 128-step ABBA replays."""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from .profile_layers import counters, duration_us, read_bytes
from .profile_p18 import schedule, spans, summarize


def profile(root, prefix):
    samples = spans(root / (prefix + "trace"), 5)
    total = summarize(samples, "tg")["mean_gpu_ms"]
    pmc = counters(root / (prefix + "pmc"))
    stage_rows = defaultdict(list)
    for sample in samples:
        for row, (stage, _) in zip(sample, schedule("tg"), strict=True):
            reads = pmc[row["Dispatch_Id"]]
            if reads["name"] != row["Kernel_Name"]:
                raise ValueError(f"counter mismatch at {row['Dispatch_Id']}")
            if stage in ("qkvg", "out", "gate_up", "down", "lm_head"):
                stage_rows[stage].append(
                    (duration_us(row), read_bytes(reads), int(row["VGPR_Count"]))
                )
    result = {}
    for name, rows in stage_rows.items():
        times, sizes, regs = zip(*rows)
        us = sum(times) / len(samples)
        size = sum(sizes) / len(samples)
        if not all(x > 0 and math.isfinite(x) for x in sizes):
            raise ValueError(f"invalid read counter for {name}")
        result[name] = {
            "us_per_step": round(us, 3),
            "bytes_per_step": round(size),
            "GB_s": round(size / us / 1000, 2),
            "vgpr": sorted(set(regs)),
        }
    return {"gpu_ms": total, "steps": len(samples), "stages": result}


def validate_abba(data, reference, no_graph=False):
    rows = data["rows"]
    if not data["greedy_exact"] or [r["build"] for r in rows] != [
        "base",
        "new",
        "new",
        "base",
    ]:
        raise ValueError("expected greedy ABBA")
    for row in rows:
        if (
            (row["prompt_sha256"], row["ids_sha"]) != reference
            or row["prefill_tokens_run"] != 2048
            or row["generated_tokens"] != 129
            or row["phase"] != "cold"
            or not 0 < row["decode_p50_ms"] <= row["decode_p95_ms"] < math.inf
        ):
            raise ValueError("workload or output mismatch")
        graph = not (row["build"] == "new" and no_graph)
        actual = (
            row["graph_captures"],
            row["graph_replays"],
            row["launches_per_decode_step"],
        )
        if actual != ((1, 128, 1) if graph else (0, 0, 629)):
            raise ValueError(f"unexpected graph counts {actual}")
    return {
        tag: {
            key: round(median(r[key] for r in rows if r["build"] == tag), 4)
            for key in ("decode_p50_ms", "decode_p95_ms", "decode_tok_s", "power_w")
        }
        for tag in ("base", "new")
    }


def report(root):
    def load(name):
        return json.loads((root / (name + ".json")).read_text())

    runs = {"graph": load("graph"), "pair": load("ab"), "single": load("single")}
    first = runs["graph"]["rows"][0]
    reference = (first["prompt_sha256"], first["ids_sha"])
    if len({r["base_sha256"] for r in runs.values()}) != 1:
        raise ValueError("different baselines")
    summary = {k: validate_abba(v, reference, k == "graph") for k, v in runs.items()}
    checks = {k: load(k) for k in ("gemm", "single-gemm", "lm")}
    if (
        not all(checks[k]["interleaved_exact"] for k in ("gemm", "single-gemm"))
        or not checks["lm"]["packed_logits_exact"]
        or checks["lm"]["edge_cases"] != "PASS"
    ):
        raise ValueError("projection mismatch")
    profiles = {
        name: profile(root, "" if name == "base" else name + "-")
        for name in ("base", "pair", "single")
    }
    return {"summary": summary, "profiles": profiles, "checks": checks, "runs": runs}


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=1))
