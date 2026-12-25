"""Run one full FFN at the final position of each pinned Meta trace."""

import argparse
import json
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import bench_down, bench_norm, bench_swiglu
from .bench_input import HEADER
from .checkpoint import REVISION, Checkpoint
from .decode import bf16_bits_to_fp32
from .quant import activation, group_sums, interleave
from .reference import BASE, TRACE, Graph, load_kernel, projection, rms
from .replay import exact
from .rows import FFN, HIDDEN


def check_rows(rows):
    modes = ["meta", "grouped", "bf16_lut"]
    if (
        not isinstance(rows, list)
        or any(not isinstance(r, dict) for r in rows)
        or [r.get("mode") for r in rows] != modes
    ):
        raise ValueError("expected three FFN modes")

    def number(x):
        return type(x) in (float, int) and math.isfinite(x)

    for row in rows:
        backend = row.get("backend")
        if (
            backend not in ("cpu", "hip")
            or backend != rows[0]["backend"]
            or row.get("revision") != REVISION
        ):
            raise ValueError("unexpected FFN environment")
        for key, limit in (("pre_codes_changed", HIDDEN), ("down_codes_changed", FFN)):
            value = row.get(key)
            if type(value) is not int or not 0 <= value <= limit:
                raise ValueError(key)
        for flag in ("pre_scale_changed", "down_scale_changed"):
            if type(row.get(flag)) is not int or row[flag] not in (0, 1):
                raise ValueError(flag)
        stages = ["pre", "pairs", "z", "down", "norm", "output"]
        if row["mode"] == "grouped":
            stages.extend(("output_meta_a8", "output_vs_control"))
        for stage in stages:
            value = row.get(stage + "_rel_l2")
            if not number(value) or value < 0:
                raise ValueError(stage)
        if backend == "hip":
            if row.get("split_exact") is not True:
                raise ValueError("FFN fusion mismatch")
            size = row.get("intermediate_bytes")
            if type(size) is not int or size <= 0:
                raise ValueError("FFN storage")
            for name, launches in (("split", 10), ("fused", 6)):
                count = row.get(name + "_launches")
                a, b = (row.get(name + suffix) for suffix in ("_p50_us", "_p95_us"))
                if (
                    type(count) is not int
                    or count != launches
                    or not number(a)
                    or not number(b)
                    or not 0 < a <= b
                ):
                    raise ValueError(name)


def prepare(graph, blocks, layer, folder):
    post = bench_down.prepare(graph, blocks, layer, folder / "down.bin")
    base = f"{BASE}layers.{layer}."
    residual = blocks[f"blk.{layer}.residual"][-1:]
    weight = bf16_bits_to_fp32(
        graph.source.rows(base + "pre_feedforward_layernorm.weight", 0, HIDDEN)
    )
    pre = rms(residual, 1e-5, weight, True)
    a, sx = activation(pre)
    branches = [
        graph.weights(base + "mlp." + name + "_proj", 0, FFN) for name in ("gate", "up")
    ]
    packed, scale, offset = (
        np.stack(parts, axis=1).reshape(FFN * 2, -1)
        for parts in zip(*branches, strict=True)
    )
    meta, grouped = (
        projection(packed, scale, offset, pre, mode, graph.kernel)
        for mode in ("meta", "grouped")
    )
    swi = bench_swiglu.encode(meta.reshape(FFN, 2))
    exact(
        "swiglu",
        blocks[f"blk.{layer}.swiglu"][-1],
        np.frombuffer(swi, "<f4", offset=meta.nbytes),
    )
    with (folder / "pairs.bin").open("wb") as f:
        f.write(HEADER.pack(b"MIGEMV01", REVISION.encode(), 0, FFN * 2, HIDDEN))
        for data in (
            a,
            group_sums(a).astype("<i4"),
            sx.astype("<f4"),
            interleave(packed),
            np.stack((scale, offset), axis=-1),
            meta,
            grouped,
        ):
            data.tofile(f)
    pre_case = bench_norm.encode(residual[0], weight.reshape(HIDDEN), True, 1e-5)
    return pre_case + bench_swiglu.with_a8(swi) + post


def replay(binary, root, fixtures, kernel):
    graph = Graph(Checkpoint(root), "meta", load_kernel(kernel))
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for task in ("vi", "code", "tool"):
            with np.load(fixtures / task / "meta" / "blocks.npz") as blocks:
                for layer in TRACE:
                    payload = prepare(graph, blocks, layer, folder)
                    proc = subprocess.run(
                        [binary.resolve(), folder / "pairs.bin", folder / "down.bin"],
                        input=payload,
                        capture_output=True,
                        check=False,
                    )
                    if proc.returncode:
                        raise RuntimeError(proc.stderr.decode())
                    rows = [json.loads(line) for line in proc.stdout.splitlines()]
                    check_rows(rows)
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
