"""Validate tail checkpoint ABBA runs against the original prefill schedule."""

import json
import sys
from pathlib import Path
from statistics import median

from .bench_longctx import digest, requests
from .p18_holdout import prompt


def validate(data, ids, assistant, ram=False):
    length, append = (513, 2561) if ram else (512, 2560)
    order = ("base", "new") if ram else ("base", "new", "new", "base")
    phases = list(requests(ids, length, 17, append, True))
    expected = [
        (tag, i // 2, phase, tokens, count)
        for i, tag in enumerate(order)
        for phase, tokens, count, _, _ in phases
    ]
    if (
        not data["greedy_exact"]
        or not data["restore_exact"]
        or data["command"][1:]
        != [*data["base_command"][1:], "--kv-cache-tail-checkpoint"]
    ):
        raise ValueError("mismatched flags or output")
    hashes = {}
    totals = {"base": [], "new": []}
    for row, (tag, run, phase, tokens, count) in zip(
        data["rows"], expected, strict=True
    ):
        hit = {
            "cold": 0,
            "append": length,
            "edit": (3073 if ram else 2560) if tag == "new" else length,
            "switch": 0,
            "restore": length + append,
        }[phase]
        skip = (
            512
            if assistant
            and (
                (phase == "append" and (tag == "base" or ram))
                or (phase == "edit" and tag == "base")
            )
            else 0
        )
        if (
            (row["build"], row["run"], row["phase"]) != (tag, run, phase)
            or row["prompt_sha256"] != digest(tokens)
            or row["cached_tokens"] != hit
            or row["prefill_tokens_run"] != len(tokens) - hit
            or bool(row.get("dflash")) != assistant
            or row.get("dflash_skipped_prefill_tokens", 0) != skip
            or row["generated_tokens"] != count
            or row["vram_cache_bytes"] > 1024 << 20
            or (ram and (row["cache_bytes"] > 1024 << 20 or row["vram_cache_bytes"]))
            or (ram and phase == "edit" and not row["ram_hits"])
            or hashes.setdefault(phase, row["ids_sha"]) != row["ids_sha"]
        ):
            raise ValueError(f"unexpected {tag}/{run}/{phase}")
        if phase == "cold":
            totals[tag].append(0)
        totals[tag][-1] += row["task_ms"]
    if hashes["edit"] != hashes["restore"]:
        raise ValueError("restore differs from edit")
    return {
        tag: {
            "total_ms": round(median(values), 3),
            "peak_cache_mib": round(
                max(r["vram_cache_bytes"] for r in data["rows"] if r["build"] == tag)
                / (1 << 20),
                3,
            ),
            "ttft_ms": {
                phase: round(
                    median(
                        r["ttft_ms"]
                        for r in data["rows"]
                        if r["build"] == tag and r["phase"] == phase
                    ),
                    3,
                )
                for phase in hashes
            },
        }
        for tag, values in totals.items()
    }


def report(root):
    ids = prompt()
    result = {}
    for mode in ("target", "assistant", "ram"):
        raw = json.loads((root / f"{mode}.json").read_text())
        result[mode] = {
            "summary": validate(raw, ids, mode != "target", ram=mode == "ram"),
            "measurements": raw,
        }
    return result


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=1))
