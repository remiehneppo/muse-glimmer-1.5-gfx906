"""Read MI50 v1 as a checkpoint without importing the writer's plan or nibble transforms."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .checkpoint import REVISION, Checkpoint, schema
from .container import open_container


def location(prefix):
    """Return section, first row, stride and section length for fused projections."""
    parent, _, leaf = prefix.rpartition(".")
    if parent.endswith(".self_attn"):
        starts = {"q_proj": 0, "k_proj": 4096, "v_proj": 4352, "gate_proj": 4608}
        if leaf in starts:
            return parent + ".qkvg", starts[leaf], 1, 8704
    if parent.endswith(".mlp") and leaf in ("gate_proj", "up_proj"):
        return parent + ".gate_up", int(leaf == "up_proj"), 2, 39936
    return prefix, 0, 1, None


def restore(native):
    """Read four lanes in each word as q[0:4] low and q[4:8] high."""
    words = native.reshape(-1, 4)
    result = np.empty(words.shape, "u1")
    for j in (0, 1):
        a, b = words[:, 2 * j], words[:, 2 * j + 1]
        result[:, j] = (a & 15) | (b << 4)
        result[:, j + 2] = (a >> 4) | (b & 240)
    return result.reshape(native.shape)


def layout():
    sections = {}
    for name, (kind, shape) in schema().items():
        if kind == "BF16":
            sections[name] = (kind, tuple(shape))
        if kind == "U8":
            dest, _, _, total = location(name.removesuffix(".weight_packed"))
            rows = total or shape[0]
            sections[dest + ".codes"] = ("U8", (rows, shape[1]))
            sections[dest + ".meta"] = ("F16", (rows, shape[1] // 128, 2))
    return sections


class Artifact:
    def __init__(self, path):
        self.entries = schema()
        specs = layout()
        offsets = open_container(path, specs)
        self.path = path
        self.specs = specs
        self.offsets = offsets

    def read_section(self, key, start, count, stride=1):
        kind, shape = self.specs[key]
        dtype = np.dtype({"U8": "u1", "F16": "<f2", "BF16": "<u2"}[kind])
        row_bytes = dtype.itemsize * int(np.prod(shape[1:]))
        span = 1 + (count - 1) * stride
        if start < 0 or start + span > shape[0]:
            raise ValueError(f"read outside {key}")
        with self.path.open("rb") as f:
            f.seek(self.offsets[key] + row_bytes * start)
            raw = f.read(row_bytes * span)
        return np.frombuffer(raw, dtype).reshape(span, *shape[1:])[::stride]

    def rows(self, name, first, count):
        kind, shape = self.entries[name]
        if first < 0 or count < 1 or first + count > shape[0]:
            raise ValueError("invalid row range")
        if kind == "BF16":
            return self.read_section(name, first, count)
        prefix, field = name.rsplit(".weight_", 1)
        section, base, stride, _ = location(prefix)
        start = base + first * stride
        if field == "packed":
            return restore(self.read_section(section + ".codes", start, count, stride))
        col = {"scale": 0, "offset": 1}[field]
        return self.read_section(section + ".meta", start, count, stride)[
            :, :, col
        ].copy()


def audit(source, artifact):
    totals = {"U8": 0, "F16": 0, "BF16": 0}
    for name, (kind, shape) in artifact.entries.items():
        for first in range(0, shape[0], 1024):
            n = min(1024, shape[0] - first)
            a = source.rows(name, first, n)
            b = artifact.rows(name, first, n)
            if (
                a.shape != b.shape
                or a.dtype != b.dtype
                or not np.array_equal(a.view("u1"), b.view("u1"))
            ):
                raise ValueError(f"mismatch {name} rows {first}..{first + n - 1}")
            if kind == "F16" and (
                not np.isfinite(a).all() or (name.endswith("_scale") and np.any(a <= 0))
            ):
                raise ValueError(
                    f"invalid metadata {name} at row range {first}:{first + n}"
                )
            if kind == "BF16" and np.any((a & 0x7F80) == 0x7F80):
                raise ValueError(f"nonfinite norm {name}")
            totals[kind] += a.nbytes
    return totals


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("artifact", type=Path)
    args = parser.parse_args()
    checkpoint = Checkpoint(args.root)
    artifact = Artifact(args.artifact)
    print(
        json.dumps(
            {
                "revision": REVISION,
                "compared_bytes": audit(checkpoint, artifact),
                "artifact_sha256": digest(args.artifact),
            },
            indent=2,
        )
    )
