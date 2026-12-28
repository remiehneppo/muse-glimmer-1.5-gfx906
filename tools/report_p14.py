"""Summarize completed P14 jobs, keeping cache misses in the edit measurements."""

import json
import statistics
import sys
from pathlib import Path


def report(root):
    for path in sorted(root.glob("*.ok")):
        if path.stem.split("-")[0] not in {"lookup", "cost", "hybrid", "dflash", "edit"}:
            continue
        if path.stem == "dflash-parity":
            continue
        rows = list(map(json.loads, path.with_suffix(".jsonl").read_text().splitlines()))
        if not rows or not all(r["greedy_exact"] for r in rows):
            raise ValueError(f"incomplete parity in {path}")
        if path.stem.startswith("edit-"):
            cold = rows[0]["ttft_ms"]
            for r in rows:
                if r["case"] == 1:
                    yield dict(job=path.stem, budget=r["budget_mib"], cached=r["cached_tokens"],
                               ttft_ms=r["ttft_ms"], saved_pct=round(100*(1-r["ttft_ms"]/cold), 2))
            continue
        for task in sorted({r["workload"] for r in rows}):
            base = [r for r in rows if r["workload"] == task and r["variant"] == "target"]
            test = [r for r in rows if r["workload"] == task and r["variant"] != "target"]
            if not base or len(test) != len(base):
                raise ValueError(f"incomplete ABBA in {path}")
            def ratio(key):
                return statistics.median(r[key] for r in test) / statistics.median(r[key] for r in base)
            yield dict(job=path.stem, task=task, n=len(test), decode_ratio=round(ratio("decode_tok_s"), 4),
                       saved_pct=round(100*(1-ratio("task_ms")), 2),
                       peak_mib=max(r["peak_vram_mib"] for r in test))


if __name__ == "__main__":
    for result in report(Path(sys.argv[1] if len(sys.argv) > 1 else ".local/p14")):
        print(json.dumps(result))
