"""Replay both source fixtures with weights read solely from .mi50 on CPU."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from .audit_artifact import Artifact
from .checkpoint import PIN, REVISION
from .reference import MODES, Graph, load_kernel
from .score import SHARD_ROWS, metadata, shard


def exact(name, expected, actual):
    if (
        expected.shape != actual.shape
        or expected.dtype != actual.dtype
        or expected.tobytes() != actual.tobytes()
    ):
        raise ValueError(f"{name}: byte mismatch")


def replay(source, folder, kernel, *, check_lut=False):
    results = {}
    previous = None
    for mode in ("bf16_lut",) if check_lut else MODES:
        expected_mode = "meta" if check_lut else mode
        path = folder / expected_mode
        ids, meta = metadata(path)
        if previous is not None:
            exact("ids", previous, ids)
        previous = ids
        description = json.loads(meta["source"])
        if (
            meta["mode"] != expected_mode + "-a8-swaBF16-globalQ4"
            or description["revision"] != REVISION
            or description["sha256"]
            != {key: value["sha256"] for key, value in PIN["files"].items()}
        ):
            raise ValueError("unexpected reference provenance")
        graph = Graph(source, mode, kernel)
        with redirect_stdout(sys.stderr):
            logits = graph.forward(ids)
        with np.load(path / "blocks.npz") as blocks:
            if str(blocks["revision"]) != REVISION or set(blocks.files) != set(
                graph.trace
            ) | {"ids", "source", "revision", "mode"}:
                raise ValueError("unexpected fixture keys or revision")
            for key, tensor in graph.trace.items():
                exact(key, blocks[key], tensor)
        for start in range(0, len(ids), SHARD_ROWS):
            shard(path, start, ids)
            with np.load(path / f"head-{start // SHARD_ROWS}.npz") as head:
                exact("logits", head["logits"], logits[start : start + SHARD_ROWS])
        results[mode] = {
            "matched_points": len(graph.trace),
            "matched_logits": logits.size,
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--kernel", type=Path)
    parser.add_argument(
        "--check-lut",
        action="store_true",
        help="compare only bf16_lut against the original meta fixture",
    )
    args = parser.parse_args()
    kernel = load_kernel(args.kernel) if args.kernel else None
    print(
        json.dumps(
            replay(
                Artifact(args.artifact), args.fixture, kernel, check_lut=args.check_lut
            ),
            indent=2,
        )
    )
