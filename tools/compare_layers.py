"""Summarize fixed/adaptive gfx906 kernel traces from 128-token probes."""

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from tools.profile_layers import duration_us, read_pass, stages, trace_samples


def summarize(root, pos, mode, adaptive):
    policy = "adaptive" if adaptive else "fixed"
    base = f"{policy}{pos}{mode}"
    trace = list(read_pass(root / base, "kernel_trace"))
    schedule = list(stages(mode, adaptive))
    repeats = 2 if mode == "pp" else 8
    layers = defaultdict(lambda: defaultdict(float))
    for layer, stage, rows in trace_samples(trace, schedule, repeats, base):
        data = layers[layer]
        us = mean(map(duration_us, rows))
        data["total"] += us
        if stage == "attention":
            row = rows[0]
            data["blocks"] = math.prod(
                int(row["Grid_Size_" + d]) // int(row["Workgroup_Size_" + d])
                for d in "XYZ"
            )
            data["vgpr"] = int(row["VGPR_Count"])
            data["lds"] = int(row["LDS_Block_Size"])
        data[stage] += us
    for layer, data in layers.items():
        kind = "global" if layer % 4 == 3 else "local"
        if layer not in range(52):
            kind = "outer"
        yield dict(
            policy=policy,
            pos=pos,
            mode=mode,
            layer=layer,
            kind=kind,
            **{
                s + "_us": round(data[s], 3)
                for s in (
                    "total",
                    "qkvg",
                    "attention",
                    "reduce",
                    "out",
                    "gate_up",
                    "down",
                    "lm_head",
                )
            },
            **{"attention_" + s: data.get(s, "") for s in ("blocks", "vgpr", "lds")},
        )


if __name__ == "__main__":
    writer = None
    for pos in (2048, 32768, 131072):
        for mode in ("pp", "tg"):
            for adaptive in (False, True):
                for result in summarize(Path(sys.argv[1]), pos, mode, adaptive):
                    if writer is None:
                        writer = csv.DictWriter(
                            sys.stdout, list(result), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(result)
