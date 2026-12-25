"""Capture full CPU LoRA traces with zero-strength and post-switch controls."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .adapters import PINS, AdapterGraph, load
from .checkpoint import PIN, REVISION, Checkpoint
from .quant import activation
from .reference import BASE, KERNEL_MODES, TRACE, fixture, load_kernel
from .replay import exact
from .score import SHARD_ROWS, metadata, shard

TASKS = ("vi", "code", "tool")


class TraceGraph(AdapterGraph):
    def linear(self, name, x):
        if name.endswith((".o_proj", ".down_proj")):
            layer = int(name.removeprefix(BASE + "layers.").split(".")[0])
            if layer in TRACE:
                key = f"blk.{layer}.{name.rsplit('.', 1)[1]}"
                codes, scale = activation(x)
                self.trace[key + ".a8"] = codes
                self.trace[key + ".sx"] = scale
        return super().linear(name, x)


def source_ids(folder, mode):
    ids, meta = metadata(folder)
    origin = json.loads(meta["source"])
    if (
        meta["mode"] != mode + "-a8-swaBF16-globalQ4"
        or origin["revision"] != REVISION
        or origin["sha256"] != {k: v["sha256"] for k, v in PIN["files"].items()}
    ):
        raise ValueError("unexpected Meta baseline")
    return ids


def verify_original(folder, ids, trace, logits):
    with np.load(folder / "blocks.npz") as blocks:
        keys = {k for k in trace if not k.endswith((".a8", ".sx"))}
        if blocks["revision"].item() != REVISION or set(blocks.files) != keys | {
            "ids",
            "source",
            "mode",
            "revision",
        }:
            raise ValueError("invalid original block trace")
        exact("ids", blocks["ids"], ids)
        for k in keys:
            exact(k, blocks[k], trace[k])
    for start in range(0, len(ids), SHARD_ROWS):
        shard(folder, start, ids)
        with np.load(folder / f"head-{start // SHARD_ROWS}.npz") as head:
            exact("logits", head["logits"], logits[start : start + SHARD_ROWS])


def capture(graph, adapters, baseline, destination, strength):
    baseline_mode = "grouped" if graph.mode == "grouped" else "meta"
    baseline = baseline / baseline_mode
    ids = source_ids(baseline, baseline_mode)
    controls = {}
    runs = [
        *((a.name, a, strength) for a in adapters),
        ("off", None, 0.0),
    ]
    if graph.mode == "meta":
        runs.insert(0, ("zero", adapters[0], 0.0))
    for tag, adapter, scale in runs:
        print(destination.name, tag, flush=True)
        graph.select(adapter, scale)
        logits = graph.forward(ids)
        if not graph.adapter:
            verify_original(baseline, ids, graph.trace, logits)
            for k, v in graph.trace.items():
                if k.endswith((".a8", ".sx")):
                    exact(k, controls.setdefault(k, v), v)
        if tag == "zero":
            continue
        path = destination / tag
        path.mkdir(parents=True)
        fixture(
            path,
            ids,
            graph.mode if tag == "off" else graph.mode + "+" + tag,
            graph.trace,
            logits,
        )
    info = {
        "revision": REVISION,
        "strength": strength,
        "pins": PINS,
        "controls": ["zero", "off"] if graph.mode == "meta" else ["off"],
    }
    (destination / "run.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    for key in ("target", "fixtures", "kernel"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--mode", choices=KERNEL_MODES, default="meta")
    parser.add_argument("--strength", type=float, default=0.75)
    args = parser.parse_args()
    if args.output.exists() or not np.isfinite(args.strength) or args.strength == 0:
        parser.error("choose a fresh output directory and finite nonzero strength")
    graph = TraceGraph(Checkpoint(args.target), args.mode, load_kernel(args.kernel))
    adapters = [load(args.root, name) for name in PINS]
    args.output.mkdir(parents=True)
    for task in TASKS:
        with TemporaryDirectory(dir=args.output) as tmp:
            path = Path(tmp) / task
            capture(graph, adapters, args.fixtures / task, path, args.strength)
            path.rename(args.output / task)
