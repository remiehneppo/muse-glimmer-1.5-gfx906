"""Isolate weight rounding from grouped accumulation using identical real A8 inputs."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from .checkpoint import REVISION, Checkpoint
from .decode import decode_fp32, decode_fp64
from .quant import activation
from .reference import Graph, bf16, load_kernel, projection


def error(actual, expected):
    denom = np.linalg.norm(expected)
    if not denom:
        raise ValueError("zero reference norm")
    return float(np.linalg.norm(actual - expected) / denom)


def isolate(weights, x, kernel):
    """Factor the gap using two dense FP64 dots, changing only weight rounding."""
    q, sx = activation(x)
    a = q.astype("f8") * sx
    exact = a @ decode_fp64(*weights).T
    fp32 = decode_fp32(*weights)
    dense = a @ fp32.astype("f8").T
    rounded = a @ bf16(fp32).astype("f8").T
    meta = projection(*weights, x, "meta", kernel).astype("f8")
    grouped = projection(*weights, x, "grouped", kernel).astype("f8")
    return {
        "meta_vs_rounded": error(meta, rounded),
        "grouped_vs_exact": error(grouped, exact),
        "fp32_vs_exact": error(dense, exact),
        "bf16_vs_fp32": error(rounded, dense),
        "grouped_vs_meta": error(grouped, meta),
        "residual_after_bf16": float(
            np.linalg.norm((grouped - meta) - (dense - rounded))
            / np.linalg.norm(rounded)
        ),
    }


def activation_errors(folder, ids):
    """Compare actual saved inputs to the output, down and vocabulary projections."""
    result = {}
    with (
        np.load(folder / "meta" / "blocks.npz") as left,
        np.load(folder / "grouped" / "blocks.npz") as right,
    ):
        if (
            str(right["revision"]) != REVISION
            or not np.array_equal(ids, right["ids"])
            or str(left["source"]) != str(right["source"])
        ):
            raise ValueError("different fixture sources or token IDs")
        for point in ("blk.0.gated", "blk.0.swiglu", "final_norm"):
            x, y = left[point], right[point]
            q, s = activation(x)
            p, t = activation(y)
            result[point] = {
                "before_a8": error(y.astype("f8"), x.astype("f8")),
                "after_a8": error(p.astype("f8") * t, q.astype("f8") * s),
                "codes_changed": int(np.count_nonzero(q != p)),
                "codes": q.size,
                "scales_changed": int(np.count_nonzero(s != t)),
            }
    return result


class Probe(Graph):
    def __init__(self, source, kernel):
        super().__init__(source, "meta", kernel)
        self.errors = {}

    def linear(self, name, x):
        n = self.source.entries[name + ".weight_packed"][-1][0]
        # Sample 32 consecutive rows at a reproducible position in every matrix.
        first = (len(self.errors) * 1009) % (n - 31)
        self.errors[name] = isolate(self.weights(name, first, 32), x, self.kernel)
        return super().linear(name, x)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--kernel", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.fixture / "meta" / "blocks.npz") as f:
        if str(f["revision"]) != REVISION:
            raise ValueError("revision mismatch")
        ids = f["ids"]
    probe = Probe(Checkpoint(args.root), load_kernel(args.kernel))
    with redirect_stdout(sys.stderr):
        probe.forward(ids)
    if len(probe.errors) != 417:
        raise ValueError("incomplete graph")
    report = {
        "revision": REVISION,
        "ids": ids.tolist(),
        "activation_errors": activation_errors(args.fixture, ids),
        "matrices": len(probe.errors),
        "rows_per_matrix": 32,
        "first_q": probe.errors["model.language_model.layers.0.self_attn.q_proj"],
    }
    for key in report["first_q"]:
        values = [point[key] for point in probe.errors.values()]
        report[key] = {"median": float(np.median(values)), "max": max(values)}
    print(json.dumps(report, indent=2, allow_nan=False))
    if (
        max(report[key]["max"] for key in ("meta_vs_rounded", "grouped_vs_exact"))
        >= 1e-5
    ):
        raise ValueError("projection exceeds reference tolerance")
