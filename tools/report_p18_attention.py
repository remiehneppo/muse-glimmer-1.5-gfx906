"""Validate dense Q4 LDS layout experiments on the MI50."""

import json
import math
import sys
from pathlib import Path

from .profile_layers import duration_us
from .profile_p18 import schedule, spans, summarize
from .report_p18_gemm import trace_hashes


def profile(samples, splits):
    result = summarize(samples, "pp")
    times = {"q4": 0.0, "reduce": 0.0}
    for sample in samples:
        for row, (stage, kernel) in zip(sample, schedule("pp"), strict=True):
            if stage != "global_attention":
                continue
            reduce = kernel == "attention_splitk_reduce"
            if not reduce and (
                "KvQ4Group" not in row["Kernel_Name"]
                or int(row["Grid_Size_Z"]) != splits
            ):
                raise ValueError("expected dense global Q4 with matching split count")
            times["reduce" if reduce else "q4"] += duration_us(row)
    q4, reduce = (value / (1000 * len(samples)) for value in times.values())
    return {
        "samples": len(samples),
        "splits": splits,
        "gpu_ms": result["mean_gpu_ms"],
        "q4_ms": round(q4, 4),
        "reduce_ms": round(reduce, 4),
        "global_pct": result["stages"]["global_attention"]["pct"],
        "reduce_pct_of_global": round(100 * reduce / (q4 + reduce), 3),
    }


def validate_layouts(rows):
    expected = {
        (pos, m, splits, variant)
        for pos, m, splits in ((32768, 129, 17), (32256, 512, 16), (130560, 512, 64))
        for variant in ("fa2_t4_k64_unroll1", "baseline", "xor_k", "xor_v", "xor_kv")
    }
    for row in rows:
        key = tuple(row[k] for k in ("pos", "m", "splits", "variant"))
        if (
            key not in expected
            or row["rel_l2"] != 0
            or row["local_mem"]
            or row["lds"] != 32768
            or not 0 < row["gpu_p50_us"] <= row["gpu_p95_us"] < math.inf
        ):
            raise ValueError(f"invalid measurement {key}")
        expected.remove(key)
    if expected:
        raise ValueError(f"missing layouts {expected}")


def report(root):
    layouts = [
        json.loads(line) for line in (root / "lds.jsonl").read_text().splitlines()
    ]
    validate_layouts(layouts)
    traces = trace_hashes(root / "base-trace", 512)
    if traces != trace_hashes(root / "candidate/muse-run-trace", 512):
        raise ValueError("adaptive trace mismatch")
    ab = json.loads((root / "ab.json").read_text())
    rows = ab["rows"]
    if (
        [r["build"] for r in rows] != ["base", "new", "new", "base"]
        or not ab["greedy_exact"]
        or len({r["prompt_sha256"] for r in rows}) != 1
        or len({r["ids_sha"] for r in rows}) != 1
        or any(
            r["prefill_tokens_run"] != 4096 or r["generated_tokens"] != 17 for r in rows
        )
    ):
        raise ValueError("invalid ABBA workload or output")
    return {
        "profile": {
            n: profile(spans(root / str(n), 2), n // 2048) for n in (32768, 131072)
        },
        "layouts": layouts,
        "trace_sha256": traces,
        "abba": ab,
    }


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=1))
