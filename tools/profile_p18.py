"""Summarize the P18 adaptive grouped-Q4 rocprofv3 kernel traces."""

import json
import sys
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

from tools.profile_layers import duration_us, read_pass, stages


def schedule(mode, short=False):
    for layer, stage, kernel in stages(mode, adaptive=True):
        if mode == "pp" and short and stage == "reduce":
            continue
        if stage in ("attention", "reduce"):
            glob = layer % 4 == 3
            if mode == "tg" and not short and glob and stage == "attention":
                kernel = "prefill_attention_fa2_s"
            stage = "global_attention" if glob else "local_attention"
        yield stage, kernel


def summarize(samples, mode, short=False):
    groups = defaultdict(list)
    expected = list(schedule(mode, short))
    for sample in samples:
        if len(sample) != len(expected):
            raise ValueError(f"{mode}: unexpected number of kernels")
        for row, (stage, kernel) in zip(sample, expected):
            if (
                "::" + kernel not in row["Kernel_Name"]
                or int(row["Scratch_Size"])
                or duration_us(row) <= 0
            ):
                raise ValueError((row["Dispatch_Id"], kernel, row["Kernel_Name"]))
            groups[stage].append(row)
    total = sum(duration_us(r) for rows in groups.values() for r in rows)
    return {
        "samples": len(samples),
        "mean_gpu_ms": round(total / len(samples) / 1000, 4),
        "stages": {
            name: {
                "ms": round(us / len(samples) / 1000, 4),
                "pct": round(100 * us / total, 2),
                "launches": len(rows) // len(samples),
                "vgpr": sorted({int(r["VGPR_Count"]) for r in rows}),
                "max_lds_bytes": max(int(r["LDS_Block_Size"]) for r in rows),
            }
            for name, rows in groups.items()
            for us in [sum(map(duration_us, rows))]
        },
    }


def spans(directory, count):
    rows = sorted(
        read_pass(directory, "kernel_trace"), key=lambda r: int(r["Dispatch_Id"])
    )
    starts = [
        i for i, r in enumerate(rows) if "::embed_lookup_norm(" in r["Kernel_Name"]
    ]
    if len(starts) < count or (directory.name == "real" and len(starts) != count):
        raise ValueError(f"{directory}: missing or unexpected samples")
    return [
        [r for r in rows[a:b] if r["Kernel_Name"] != "__amd_rocclr_copyBuffer"]
        for a, b in pairwise(starts[-count:] + [len(rows)])
    ]


def report(root):
    real = spans(root / "real", 8)
    # Exclude first-token sampling, absent in the synthetic prefill probe.
    for name in ("greedy_stage2", "logits_argmax_stage1"):
        if "::" + name not in real[3].pop()["Kernel_Name"]:
            raise ValueError("unexpected first-token sampler")
    return {
        "real_2k_pp": summarize(real[:4], "pp", short=True),
        "real_2k_tg": summarize(real[4:], "tg", short=True),
        "probe_32k_pp": summarize(spans(root / "pp", 2), "pp"),
        "probe_32k_tg": summarize(spans(root / "tg", 5), "tg"),
    }


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2))
