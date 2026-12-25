"""Prepare deterministic MI50 GEMV cases from layer zero and the LM head."""

import argparse
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .audit_artifact import Artifact, restore
from .checkpoint import REVISION
from .quant import activation, group_sums
from .reference import BASE, load_kernel, projection

SHAPES = {
    "qkvg": BASE + "layers.0.self_attn.qkvg",
    "o": BASE + "layers.0.self_attn.o_proj",
    "gate_up": BASE + "layers.0.mlp.gate_up",
    "down": BASE + "layers.0.mlp.down_proj",
    "head": "lm_head",
}
HEADER = struct.Struct("<8s40sIII")


def prepare(source, section, path, kernel, seed=906):
    codes = section + ".codes"
    meta = section + ".meta"
    n, half = source.specs[codes][1]
    k = half * 2
    x = np.random.default_rng(seed).normal(size=(1, k)).astype("f4")
    a, sx = activation(x)
    expected = np.empty((2, n), "<f4")
    with path.open("xb") as f:
        f.write(HEADER.pack(b"MIGEMV01", REVISION.encode(), seed, n, k))
        f.write(a.tobytes())
        f.write(group_sums(a).astype("<i4").tobytes())
        f.write(sx.astype("<f4").tobytes())
        for first in range(0, n, 1024):
            count = min(1024, n - first)
            tile = source.read_section(codes, first, count)
            params = source.read_section(meta, first, count)
            f.write(tile.tobytes())
            packed = restore(tile)
            for i, mode in enumerate(("meta", "grouped")):
                expected[i, first : first + count] = projection(
                    packed, params[:, :, 0], params[:, :, 1], x, mode, kernel
                )[0]
        for first in range(0, n, 1024):
            f.write(source.read_section(meta, first, min(1024, n - first)).tobytes())
        if not np.isfinite(expected).all():
            raise ValueError("non-finite oracle")
        f.write(expected.tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--kernel", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    source = Artifact(args.artifact)
    kernel = load_kernel(args.kernel)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        folder = Path(tmp) / "inputs"
        folder.mkdir()
        for name, section in SHAPES.items():
            prepare(source, section, folder / (name + ".bin"), kernel)
            print(name, flush=True)
        folder.rename(args.output)
