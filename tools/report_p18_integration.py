"""Compare the P17 and P18 cache-enabled adaptive DFlash workers."""

import json
import math
import sys
from pathlib import Path
from statistics import median

from .bench_longctx import digest
from .p18_holdout import prompt

METRICS = (
    "task_ms",
    "ttft_ms",
    "decode_p95_ms",
    "power_w",
    "output_tok_j",
    "peak_vram_mib",
)
LENGTHS = (512, 4096)
ORDER = ("base", "new", "new", "base") * 3


def validate_gateway(rows, checks):
    if (
        checks["other_status"] != 404
        or checks["owner_status"] != 200
        or checks["restarts"]
        or not rows["interrupt"]["cancelled"]
        or rows["recovery"]["queue_ms"] <= 0
    ):
        raise ValueError("cancel isolation or recovery failed")
    cold = rows["cold"]
    for name in ("cold", "repeat", "isolated", "restore", "revisit", "recovery"):
        row = rows[name]
        expected = 0 if name in ("cold", "isolated") else cold["prompt_tokens"]
        if (
            row["cached_tokens"] != expected
            or row["cancelled"]
            or row["prefill_tokens_run"] + expected != cold["prompt_tokens"]
            or any(
                row[k] != cold[k]
                for k in ("prompt_sha256", "output_sha256", "content_sha256")
            )
            or not 0 < row["first_sse_ms"] <= row["content_ms"] <= row["done_ms"]
            or not 0 < row["first_jsonl_ms"] <= row["final_jsonl_ms"] <= row["done_ms"]
        ):
            raise ValueError(f"{name}: invalid cache hit, timing or output")
    if (
        rows["restore"]["vram_hits"] <= rows["isolated"]["vram_hits"]
        or rows["revisit"]["ram_hits"] <= rows["pressure3"]["ram_hits"]
        or not rows["pressure3"]["evictions"]
        or not rows["pressure3"]["vram_demotions"]
    ):
        raise ValueError("expected VRAM and RAM restores under cache pressure")
    for name, row in rows.items():
        if (
            name != "interrupt"
            and max(row["cache_bytes"], row["vram_cache_bytes"]) > 128 << 20
        ):
            raise ValueError("cache budget exceeded")


def distribution(values):
    mid = median(values)
    return {
        "median": round(mid, 6),
        "mad": round(median(abs(v - mid) for v in values), 6),
    }


def summarize(data, ids):
    if (
        data["base_command"][1:] != data["command"][1:]
        or not data["greedy_exact"]
        or data["prompt_sha256"] != digest(ids)
        or data["tokens"] != 33
        or data["append"]
    ):
        raise ValueError("inconsistent workload")
    groups = {n: {"base": [], "new": []} for n in LENGTHS}
    hashes = {}
    expected = ((i // 2, tag, n) for i, tag in enumerate(ORDER) for n in LENGTHS)
    for row, (run, tag, n) in zip(data["rows"], expected, strict=True):
        if (
            (row["run"], row["build"], row["length"]) != (run, tag, n)
            or row["phase"] != "cold"
            or not row["dflash"]
            or row["cached_tokens"]
            or row["prefill_tokens_run"] != n
            or row["generated_tokens"] != 33
            or row["prompt_sha256"] != digest(ids[:n])
            or hashes.setdefault(n, row["ids_sha"]) != row["ids_sha"]
            or row["dflash_skipped_prefill_tokens"]
            != (2048 if n == 4096 and tag == "new" else 0)
        ):
            raise ValueError(f"invalid request at {run}/{tag}/{n}")
        if any(not row[k] or not 0 < row[k] < math.inf for k in METRICS):
            raise ValueError("invalid measurement")
        groups[n][tag].append(row)
    result = {}
    for n, arms in groups.items():
        result[n] = {
            tag: {key: distribution([r[key] for r in rows]) for key in METRICS}
            for tag, rows in arms.items()
        }
        result[n]["change_pct"] = {
            key: round(
                100
                * (
                    result[n]["new"][key]["median"] / result[n]["base"][key]["median"]
                    - 1
                ),
                3,
            )
            for key in METRICS
        }
    totals = {
        tag: distribution(
            [
                sum(groups[n][tag][i]["task_ms"] for n in LENGTHS)
                for i in range(len(ORDER) // 2)
            ]
        )
        for tag in ("base", "new")
    }
    delta = 100 * (totals["new"]["median"] / totals["base"]["median"] - 1)
    return {
        "by_length": result,
        "two_turn_ms": totals,
        "task_change_pct": round(delta, 3),
        "performance_gate": delta <= -5
        and result[512]["change_pct"]["ttft_ms"] <= 2
        and all(result[n]["change_pct"]["decode_p95_ms"] <= 2 for n in LENGTHS),
    }


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    print(
        json.dumps(
            {"result": summarize(data, prompt()), "measurements": data}, indent=1
        )
    )
