"""Replay interleaved gate/up pairs against pinned Meta SwiGLU traces."""

import argparse
import json
from pathlib import Path

import numpy as np

from .bench_norm import run as run_cases
from .checkpoint import REVISION, Checkpoint
from .quant import activation, group_sums
from .reference import BASE, TRACE, Graph, load_kernel, sigmoid
from .rows import FFN


def _exact(name, expected, actual):
    if (
        expected.shape != actual.shape
        or expected.dtype != actual.dtype
        or expected.tobytes() != actual.tobytes()
    ):
        raise ValueError(f"{name}: byte mismatch")


def encode(pairs):
    if (
        not isinstance(pairs, np.ndarray)
        or pairs.dtype != np.float32
        or pairs.shape != (FFN, 2)
        or not np.isfinite(pairs).all()
    ):
        raise ValueError("expected finite float32 gate/up pairs")
    gate, up = pairs.T
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        z = gate * sigmoid(gate) * up
    if not np.isfinite(z).all():
        raise ValueError("non-finite SwiGLU output")
    return (
        pairs.astype("<f4", copy=False).tobytes()
        + z.astype("<f4", copy=False).tobytes()
    )


def with_a8(data):
    if len(data) != FFN * 12:
        raise ValueError("invalid SwiGLU input size")
    z = np.frombuffer(data, "<f4", offset=FFN * 8)[None, :]
    codes, scale = activation(z)
    return b"".join(
        (
            data,
            scale.astype("<f4").tobytes(),
            codes.tobytes(),
            group_sums(codes).astype("<i4").tobytes(),
        )
    )


def run(binary, cases):
    return run_cases(binary, [(name, with_a8(data)) for name, data in cases])


def synthetic():
    pairs = np.zeros((FFN, 2), "f4")
    yield "zero", encode(pairs)
    pairs[:, 0] = 32
    pairs[:6, 1] = np.array([-3.5, -2.5, -0.5, 0.5, 1.5, 2.5]) / 32
    pairs[-1, 1] = -127 / 32
    yield "last_peak_ties", encode(pairs)
    pairs[-1, 1] = 127.6 / 32
    pairs[:, 1] *= np.float32(2**-24)
    yield "clip", encode(pairs)
    yield (
        "random",
        encode(np.random.default_rng(906).normal(size=pairs.shape).astype("f4")),
    )


def traces(root, fixtures, kernel):
    graph = Graph(Checkpoint(root), "grouped", load_kernel(kernel))
    for task in ("vi", "code", "tool"):
        with np.load(fixtures / task / "grouped" / "blocks.npz") as f:
            if (
                f["revision"].item() != REVISION
                or f["mode"].item() != "grouped-a8-swaBF16-globalQ4"
            ):
                raise ValueError("unexpected grouped fixture")
            for layer in TRACE:
                base = f"{BASE}layers.{layer}."
                x = graph.norm(
                    base + "pre_feedforward_layernorm", f[f"blk.{layer}.residual"], 1e-5
                )
                pairs = np.stack(
                    [
                        graph.linear(base + "mlp." + key + "_proj", x)
                        for key in ("gate", "up")
                    ],
                    axis=-1,
                )
                saved = f[f"blk.{layer}.swiglu"]
                for token, row in enumerate(pairs):
                    data = encode(row)
                    _exact(
                        "swiglu",
                        saved[token],
                        np.frombuffer(data, "<f4", offset=row.nbytes),
                    )
                    yield f"{task}/{layer}/{token}", data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    for arg in ("target", "fixtures", "kernel"):
        parser.add_argument("--" + arg, type=Path)
    args = parser.parse_args()
    paths = (args.target, args.fixtures, args.kernel)
    if any(paths) and not all(paths):
        parser.error("supply --target, --fixtures and --kernel together")
    cases = list(synthetic())
    if all(paths):
        cases.extend(traces(*paths))
    for row in run(args.binary, cases):
        print(json.dumps(row, allow_nan=False))
