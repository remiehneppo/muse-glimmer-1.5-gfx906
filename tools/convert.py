"""Stream the pinned checkpoint to paired-FFN MI50 format and verify all bytes."""

import argparse
import math
import resource
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .audit_artifact import Artifact, audit
from .checkpoint import Checkpoint, schema
from .container import open_container, write
from .quant import deinterleave, interleave
from .rows import LAYERS, QKVG_ORDER

BLOCK = 512


def plan():
    """Map packed and metadata sections to source prefixes in storage order."""
    specs = {}
    sources = {}
    raw = schema()

    def matrix(dest, *branches):
        rows = sum(raw[b + ".weight_packed"][1][0] for b in branches)
        width = raw[branches[0] + ".weight_packed"][1][1]
        specs[dest + ".codes"] = ("U8", (rows, width))
        specs[dest + ".meta"] = ("F16", (rows, width // 128, 2))
        sources[dest + ".codes"] = sources[dest + ".meta"] = branches

    base = "model.language_model."
    for key in ("lm_head", base + "embed_tokens"):
        matrix(key, key)
    for i in range(LAYERS):
        prefix = f"{base}layers.{i}."
        attn = prefix + "self_attn."
        mlp = prefix + "mlp."
        matrix(attn + "qkvg", *(attn + k + "_proj" for k in QKVG_ORDER))
        matrix(attn + "o_proj", attn + "o_proj")
        matrix(mlp + "gate_up", mlp + "gate_proj", mlp + "up_proj")
        matrix(mlp + "down_proj", mlp + "down_proj")
    for name, (dtype, shape) in raw.items():
        if dtype == "BF16":
            specs[name] = (dtype, tuple(shape))
            sources[name] = (name,)
    return specs, sources


def batches(source, section, branches):
    """Yield original rows. Only gate/up are paired, QKVG is concatenated."""
    if section.endswith(".weight"):
        yield (source.rows(section, 0, source.entries[section][-1][0]),)
        return
    paired = len(branches) == 2
    groups = [branches] if paired else [(b,) for b in branches]
    for group in groups:
        n = source.entries[group[0] + ".weight_packed"][-1][0]
        for first in range(0, n, BLOCK):
            count = min(BLOCK, n - first)
            if section.endswith(".codes"):
                yield tuple(
                    source.rows(b + ".weight_packed", first, count) for b in group
                )
            else:
                yield tuple(
                    np.stack(
                        [
                            source.rows(b + ".weight_" + s, first, count)
                            for s in ("scale", "offset")
                        ],
                        axis=-1,
                    )
                    for b in group
                )


def chunks(source, section, branches):
    for parts in batches(source, section, branches):
        data = parts[0]
        if len(parts) == 2:
            data = np.stack(parts, axis=1).reshape(-1, *data.shape[1:])
        if section.endswith(".codes"):
            data = interleave(data)
        yield memoryview(data).cast("B")


def verify(source, path, specs, sources):
    offsets = open_container(path, specs)
    with path.open("rb") as stream:
        for section, branches in sources.items():
            stream.seek(offsets[section])
            for parts in batches(source, section, branches):
                ref = parts[0]
                data = np.frombuffer(
                    stream.read(ref.nbytes * len(parts)), ref.dtype
                ).reshape(-1, *ref.shape[1:])
                if section.endswith(".codes"):
                    data = deinterleave(data)
                for index, expected in enumerate(parts):
                    actual = data[index :: len(parts)]
                    if not np.array_equal(
                        np.ascontiguousarray(actual).view("u1"),
                        np.ascontiguousarray(expected).view("u1"),
                    ):
                        raise ValueError(
                            f"inverse mismatch in {section} branch {index}"
                        )
            dtype, shape = specs[section]
            if stream.tell() - offsets[section] != math.prod(shape) * (
                1 if dtype == "U8" else 2
            ):
                raise ValueError(f"incomplete comparison of {section}")


def convert(source, path, specs=None, sources=None):
    target = specs is None and sources is None
    if target:
        specs, sources = plan()
    # Publish only after the inverse check, never replace an existing target.
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        candidate = Path(tmp) / "model.mi50"
        write(candidate, specs, lambda name: chunks(source, name, sources[name]))
        print("written, checking inverse", flush=True)
        if target:
            audit(source, Artifact(candidate))
        else:
            verify(source, candidate, specs, sources)
        path.hardlink_to(candidate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.path.exists() and not args.verify_only:
        parser.error("destination exists, use --verify-only to check it")
    source = Checkpoint(args.root)
    print("checkpoint verified", flush=True)
    if args.verify_only:
        audit(source, Artifact(args.path))
    else:
        convert(source, args.path)
    print(
        f"verified 418 matrices and 209 norms, bytes={args.path.stat().st_size} peak_rss_kib={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}"
    )
