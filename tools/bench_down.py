"""Replay one decode position per traced block using the pinned Meta checkpoint."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .bench_input import HEADER
from .checkpoint import REVISION, Checkpoint
from .decode import bf16_bits_to_fp32
from .quant import activation, group_sums, interleave
from .reference import BASE, TRACE, Graph, load_kernel, projection, rms
from .replay import exact
from .rows import FFN, HIDDEN


def prepare(graph, blocks, layer, path):
    if (
        blocks["revision"].item() != REVISION
        or blocks["mode"].item() != "meta-a8-swaBF16-globalQ4"
    ):
        raise ValueError("expected pinned Meta fixture")
    base = f"{BASE}layers.{layer}."

    def last(key, width):
        data = blocks[f"blk.{layer}.{key}"]
        if (
            data.shape != (len(blocks["ids"]), width)
            or data.dtype != np.float32
            or not np.isfinite(data[-1]).all()
        ):
            raise ValueError(f"invalid trace {key}")
        return data[-1:]

    z = last("swiglu", FFN)
    residual = last("residual", HIDDEN)
    x = last("x", HIDDEN)
    packed, scale, offset = graph.weights(base + "mlp.down_proj", 0, HIDDEN)
    weight = bf16_bits_to_fp32(
        graph.source.rows(base + "post_feedforward_layernorm.weight", 0, HIDDEN)
    )
    meta, grouped = (
        projection(packed, scale, offset, z, mode, graph.kernel)
        for mode in ("meta", "grouped")
    )
    exact("down", last("ffn", HIDDEN), meta)
    norm = rms(meta, 1e-8, weight, True)
    exact("post-norm residual", x, residual + norm)
    a, sx = activation(z)
    with path.open("wb") as stream:
        stream.write(HEADER.pack(b"MIGEMV01", REVISION.encode(), 0, HIDDEN, FFN))
        for data in (
            a,
            group_sums(a).astype("<i4"),
            sx.astype("<f4"),
            interleave(packed),
            np.stack((scale, offset), axis=-1),
            meta,
            grouped,
        ):
            stream.write(data.tobytes())
    return b"".join(data.tobytes() for data in (weight, residual, norm, x))


def replay(binary, root, fixtures, kernel):
    graph = Graph(Checkpoint(root), "meta", load_kernel(kernel))
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "down.bin"
        for task in ("vi", "code", "tool"):
            with np.load(fixtures / task / "meta" / "blocks.npz") as blocks:
                for layer in TRACE:
                    data = prepare(graph, blocks, layer, path)
                    proc = subprocess.run(
                        [binary.resolve(), path],
                        input=data,
                        capture_output=True,
                        check=False,
                    )
                    if proc.returncode:
                        raise RuntimeError(proc.stderr.decode())
                    rows = [json.loads(line) for line in proc.stdout.splitlines()]
                    if [row["mode"] for row in rows] != ["meta", "grouped", "bf16_lut"]:
                        raise ValueError("incomplete down report")
                    for row in rows:
                        yield dict(
                            task=task, layer=layer, token=len(blocks["ids"]) - 1, **row
                        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    for arg in ("target", "fixtures", "kernel"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    for result in list(replay(args.binary, args.target, args.fixtures, args.kernel)):
        print(json.dumps(result, allow_nan=False))
