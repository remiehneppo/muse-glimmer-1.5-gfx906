"""Small CPU integration check of adapter switching on isolated blocks."""

import argparse
import json
from pathlib import Path

import numpy as np

from .adapters import PINS, AdapterGraph, load
from .checkpoint import REVISION, Checkpoint
from .reference import load_kernel, rms
from .replay import exact


def check(graph, blocks, adapter, layer):
    ids = blocks["ids"]
    if (
        blocks["revision"].item() != REVISION
        or blocks["mode"].item() != "meta-a8-swaBF16-globalQ4"
    ):
        raise ValueError("unexpected fixture")

    def run():
        x = (
            rms(graph.embedding(ids), 1e-5)
            if layer == 0
            else blocks[f"blk.{layer - 1}.x"]
        )
        out = graph.block(layer, x)
        if not np.isfinite(out).all():
            raise ValueError("invalid block output")
        return out

    def original():
        run()
        for name, value in graph.trace.items():
            exact(name, blocks[name], value)

    graph.select(adapter, 0.0)
    original()
    graph.select(adapter, 0.75)
    enabled = run()
    ref = blocks[f"blk.{layer}.x"]
    diff = enabled.astype("f8") - ref
    graph.select(None)
    original()
    return {
        "adapter": adapter.name,
        "strength": 0.75,
        "tokens": len(ids),
        "zero_and_off_exact": True,
        "layer": layer,
        "change_rel_l2": float(np.linalg.norm(diff) / np.linalg.norm(ref.astype("f8"))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for arg in ("target", "fixtures", "kernel"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    graph = AdapterGraph(Checkpoint(args.target), "meta", load_kernel(args.kernel))
    results = []
    for name in PINS:
        adapter = load(args.root, name)
        for task in ("vi", "code", "tool"):
            with np.load(args.fixtures / task / "meta" / "blocks.npz") as blocks:
                for layer in (0, 2):
                    results.append(
                        dict(task=task, **check(graph, blocks, adapter, layer))
                    )
    print(json.dumps(results, allow_nan=False, indent=2))
