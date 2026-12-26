"""Check RMSNorm and A8 against the pinned Meta CPU reference."""

import argparse
import json
import struct
import subprocess
from pathlib import Path

import numpy as np

from .checkpoint import REVISION, Checkpoint
from .decode import bf16_bits_to_fp32
from .quant import activation, group_sums
from .reference import BASE, TRACE, rms


def encode(x, weight, centered, eps, measure=False):
    if x.ndim != 1 or x.shape != weight.shape or x.size not in (4096, 6656, 19968):
        raise ValueError("invalid vector shape")
    x = x.astype("<f4")
    weight = weight.astype("<f4")
    k = x.size
    norm = rms(x.reshape(1, k), eps, weight, centered)
    codes, scale = activation(norm)
    return b"".join(
        (
            struct.pack("<IIIf", k, centered, measure, eps),
            x.tobytes(),
            weight.tobytes(),
            norm.astype("<f4").tobytes(),
            scale.astype("<f4").tobytes(),
            codes.tobytes(),
            group_sums(codes).astype("<i4").tobytes(),
        )
    )


def synthetic():
    rng = np.random.default_rng(906)
    for k in (4096, 6656, 19968):
        x = np.zeros(k, "f4")
        w = np.zeros_like(x)
        yield "zero", encode(x, w, True, 1e-5)
        x[-1] = -32
        yield "last_wave", encode(x, w, True, 1e-8)
        # Constant input makes norm exactly one in FP32 at epsilon 1e-8.
        x.fill(1)
        w[:8] = [-126.5, -3.5, -2.5, -0.5, 0.5, 1.5, 2.5, 3.5]
        w[-1] = 127
        yield "ties", encode(x, w, False, 1e-8)
        w[-1] = 127.6
        yield "clip", encode(x, w * np.float32(2**-24), False, 1e-8)
        x = rng.normal(size=k).astype("f4")
        w = rng.uniform(-0.5, 0.5, size=k).astype("f4")
        yield "random", encode(x, w, True, 1e-5, True)


def traces(root, fixtures):
    source = Checkpoint(root)
    for task in ("vi", "code", "tool"):
        with np.load(fixtures / task / "grouped" / "blocks.npz") as f:
            if f["revision"].item() != REVISION or not f["mode"].item().startswith(
                "grouped-"
            ):
                raise ValueError("unexpected trace")
            for i in (*TRACE, None):
                layer = "norm" if i is None else f"layers.{i}.pre_feedforward_layernorm"
                key = "blk.51.x" if i is None else f"blk.{i}.residual"
                w = bf16_bits_to_fp32(source.rows(BASE + layer + ".weight", 0, 6656))
                for token, x in enumerate(f[key]):
                    if i is None:
                        np.testing.assert_array_equal(
                            rms(x[None], 1e-5, w)[0], f["final_norm"][token]
                        )
                    yield f"{task}/{layer}/{token}", encode(x, w, i is not None, 1e-5)


def run(binary, cases):
    names, data = zip(*cases, strict=True)
    proc = subprocess.run(
        [Path(binary).resolve()], input=b"".join(data), capture_output=True, check=False
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode().strip())
    return [
        dict(case=name, **json.loads(line))
        for name, line in zip(names, proc.stdout.splitlines(), strict=True)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--fixtures", type=Path)
    args = parser.parse_args()
    if bool(args.target) != bool(args.fixtures):
        parser.error("supply both --target and --fixtures")
    cases = list(synthetic())
    if args.target:
        cases.extend(traces(args.target, args.fixtures))
    results = run(args.binary, cases)
    for row in results:
        print(json.dumps(row, allow_nan=False))
