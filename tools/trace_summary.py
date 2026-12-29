"""Rank per-layer HIP timings by p95, separating phases and batch sizes."""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(lines, request_id=None, phase=None):
    samples = defaultdict(list)
    for line in lines:
        if not line.startswith("{"):
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue  # A live file can end in a partially written record.
        if item.get("event") != "layers":
            continue
        if request_id and request_id != item["request_id"]:
            continue
        if phase and phase != item["phase"]:
            continue
        for layer in item["layers"]:
            key = item["phase"], item["rows"], layer["layer"]
            samples[key].append(layer["gpu_us"])
    result = []
    for (stage, rows, layer), values in samples.items():
        values.sort()
        p95 = values[math.ceil(len(values) * 0.95) - 1]
        result.append((stage, rows, layer, len(values), median(values), p95))
    return sorted(result, key=lambda row: -row[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", type=Path, nargs="?", default=Path(".local/logs/inference.jsonl")
    )
    parser.add_argument("--request-id")
    parser.add_argument("--phase")
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be positive")
    try:
        with args.path.open(encoding="utf-8") as log:
            result = summarize(log, args.request_id, args.phase)
    except OSError as exc:
        parser.error(str(exc))
    if not result:
        sys.exit("No matching layer timings. Check the trace flag and filters.")
    print("phase           rows   layer   samples       p50_us       p95_us")
    for phase, rows, layer, count, p50, p95 in result[: args.top]:
        print(f"{phase:14} {rows:5} {layer:7} {count:9} {p50:12.2f} {p95:12.2f}")


if __name__ == "__main__":
    main()
