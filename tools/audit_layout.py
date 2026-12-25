"""Check experimental layouts against the original QAT bytes on the host."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .audit_artifact import Artifact, restore
from .audit_rows import read_layer
from .bench_input import SHAPES
from .checkpoint import REVISION, Checkpoint
from .rows import VOCAB, QuantMatrix, merge_layer
from .weight_layout import encode

EMBED = "model.language_model.embed_tokens"


def matrices(source):
    layer = read_layer(source, 0)
    yield from merge_layer(layer, "paired").items()
    yield "gate_up_split", merge_layer(layer, "split")["gate_up"]
    del layer
    for op, name in (("embedding", EMBED), ("head", "lm_head")):
        yield (
            op,
            QuantMatrix(
                *(
                    source.rows(name + ".weight_" + field, 0, VOCAB)
                    for field in ("packed", "scale", "offset")
                )
            ),
        )


def check_rows(matrix, layout, ids):
    actual = layout.read(ids)
    for field in ("packed", "scale", "offset"):
        expected = getattr(matrix, field)[ids]
        if not np.array_equal(
            expected.view("u1"), np.ascontiguousarray(getattr(actual, field)).view("u1")
        ):
            raise ValueError(f"{field} differs from QAT at batch starting {ids[0]}")


def check_loads(matrix, layout):
    """Model aligned loads by flat byte offset independently of Layout.read."""
    ids = np.array([0, matrix.rows // 2, matrix.rows - 1])
    groups = np.arange(matrix.groups)
    offsets = (
        ids[:, None] * matrix.groups + groups
        if layout.order == "row"
        else groups * matrix.rows + ids[:, None]
    )
    counts = {}
    for width in (4, 8, 16):
        if layout.codes.ctypes.data % width:
            raise ValueError("unaligned W4 buffer")
        lanes = 128 // width
        positions = offsets[..., None] * lanes + np.arange(lanes)
        vectors = layout.codes.reshape(-1).view(f"V{width}")[positions]
        packed = restore(vectors.view("u1").reshape(len(ids), -1))
        if not np.array_equal(packed, matrix.packed[ids]):
            raise ValueError(f"incorrect {width}-byte load")
        counts[str(width * 8)] = lanes
    return counts


def audit(op, matrix, metadata, order, artifact):
    start = perf_counter()
    layout = encode(matrix, metadata, order)
    pack_ms = (perf_counter() - start) * 1000
    canonical = metadata == "paired" and order == "row" and op != "gate_up_split"
    if canonical:
        section = EMBED if op == "embedding" else SHAPES[op]
        for suffix, data in ((".codes", layout.codes), (".meta", layout.params)):
            for i in range(0, matrix.rows, 1024):
                block = data[i : i + 1024]
                original = artifact.read_section(section + suffix, i, len(block))
                if block.tobytes() != original.tobytes():
                    raise ValueError(f"artifact mismatch: {section}{suffix} row {i}")
    start = perf_counter()
    for i in range(0, matrix.rows, 1024):
        check_rows(matrix, layout, np.arange(i, min(i + 1024, matrix.rows)))
    scan_ms = (perf_counter() - start) * 1000
    shared_codes = order == "row" and op != "gate_up_split"
    extra = layout.params.nbytes if shared_codes else layout.nbytes
    result = {
        "op": op,
        "n": matrix.rows,
        "k": matrix.k,
        "metadata": metadata,
        "order": order,
        "bytes": layout.nbytes,
        "extra_bytes_if_retained": 0 if canonical else extra,
        "loads_per_group_by_bits": check_loads(matrix, layout),
        "artifact_checked": canonical,
        "qat_exact": True,
        "pack_ms": round(pack_ms, 3),
        "scan_and_verify_ms": round(scan_ms, 3),
    }
    if op == "embedding":
        ids = np.random.default_rng(906).integers(0, matrix.rows, 256)
        check_rows(matrix, layout, ids)
        start = perf_counter()
        for idx in ids:
            layout.read([idx])
        result["mean_gather_restore_us"] = round(
            (perf_counter() - start) * 1e6 / len(ids), 3
        )
    return result


def run(root, path):
    source = Checkpoint(root)
    artifact = Artifact(path)
    results = []
    for op, matrix in matrices(source):
        for metadata in ("paired", "split"):
            for order in ("row", "group"):
                results.append(audit(op, matrix, metadata, order, artifact))
    return {
        "backend": "cpu numpy",
        "revision": REVISION,
        "layer": 0,
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("artifact", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.artifact), indent=2, allow_nan=False))
