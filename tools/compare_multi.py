"""Compare matched HTTP runs of tools.bench_multi, retaining cold/warm separation."""

import argparse
import json
import statistics
from pathlib import Path


def compare(serial, candidate):
    if serial["slots"] != 1 or candidate["slots"] != 3:
        raise ValueError("expected S=1 baseline and S=3 candidate")
    for field in ("engine", "max_tokens", "cold"):
        if serial[field] != candidate[field]:
            raise ValueError(f"mismatched {field}")

    def groups(report):
        if report["errors"]:
            raise ValueError("benchmark contains errors")
        return [g for g in report["groups"] if g["workload"] == "http"]

    data = {}
    for a, b in zip(groups(serial), groups(candidate), strict=True):
        n = a["clients"]
        if n != b["clients"] or a["warmup"] != b["warmup"]:
            raise ValueError("mismatched client counts or warmups")
        for group in (a, b):
            if len(group["rows"]) != n or any(
                row.get("error") or not row.get("dflash_cycles")
                for row in group["rows"]
            ):
                raise ValueError("missing DFlash generation")
        for left, right in zip(a["rows"], b["rows"], strict=True):
            for key in ("prompt_tokens", "completion_tokens"):
                if left[key] != right[key]:
                    raise ValueError(f"mismatched {key}")
        if a["warmup"]:
            continue
        if b["max_overlapping_streams"] != min(n, 3):
            raise ValueError("generation overlap was not observed")
        data.setdefault(n, []).append((a, b))

    def summarize(entries):
        rows = [r for g in entries for r in g["rows"]]
        out = {"runs": len(entries), "requests": len(rows)}
        for field in (
            "queue_ms",
            "queued_to_first_token_ms",
            "wall_ms",
            "cached_tokens",
            "prompt_tokens",
            "completion_tokens",
            "decode_tok_s",
        ):
            out[field] = round(statistics.median(r[field] for r in rows), 4)
        out["total_tok_s"] = statistics.median(g["completion_tok_s"] for g in entries)
        out["peak_vram_mib"] = max(r["peak_vram_mib"] for r in rows)
        return out

    if not data:
        raise ValueError("no measured groups")
    result = {}
    for n, pairs in data.items():
        left, right = (summarize(col) for col in zip(*pairs, strict=True))
        baseline = left["queue_ms"]
        reduction = 100 * (1 - right["queue_ms"] / baseline) if baseline else None
        ratio = right["total_tok_s"] / left["total_tok_s"]
        result[n] = {
            "serial": left,
            "multi": right,
            "throughput_ratio": round(ratio, 4),
            "queue_reduction_pct": round(reduction, 3)
            if reduction is not None
            else None,
            "queue_gate": (reduction is not None and reduction >= 70)
            if n >= 4
            else None,
            "throughput_gate": ratio >= 1.2
            if n == 3 and 8192 <= left["prompt_tokens"] <= 32768
            else None,
            "single_session_gate": ratio >= 0.95 if n == 1 else None,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    results = compare(
        json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text())
    )
    print(json.dumps(results, indent=2))
    return int(
        any(
            r[k] is False
            for r in results.values()
            for k in ("queue_gate", "throughput_gate", "single_session_gate")
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
