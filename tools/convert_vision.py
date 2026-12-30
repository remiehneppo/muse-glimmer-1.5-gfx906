"""Pack the pinned fourth shard into a lossless, group-major MI50 vision container."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .checkpoint import verify_file
from .container import open_container, write
from .fetch_target import ROOT
from .model_dir import model_dir

SHARD = "model-00004-of-00004.safetensors"
PIN = {
    "size": 1655356584,
    "sha256": "6508c18bc571cbda27c20d9108741641b9ac0cf4bc180efc1cf032512650acd5",
}


def pack(source):
    verify_file(source, PIN)
    with source.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    arrays = {}
    mapped = np.memmap(source, mode="r", dtype="u1")
    for name, desc in header.items():
        dtype = {"BF16": "<u2", "F16": "<u2", "U8": "u1", "I8": "u1"}[desc["dtype"]]
        arrays[name] = np.ndarray(
            buffer=mapped,
            dtype=dtype,
            shape=tuple(desc["shape"]),
            offset=8 + size + desc["data_offsets"][0],
        )
    # Group metadata is read by adjacent half-waves. Preserve all FP16 bits.
    specs, parts = {}, {}
    for name, desc in header.items():
        a = arrays[name]
        if desc["dtype"] == "BF16":
            specs[name] = ("BF16", a.shape)
            parts[name] = (a,)
        elif name.endswith(".weight_scale"):
            base = name.removesuffix(".weight_scale")
            minimum = arrays.get(base + ".weight_min")
            codes = arrays[base + (".weight" if minimum is None else ".weight_packed")]
            width = 32 if minimum is None else 16
            specs[base + ".codes"] = ("U8", (*a.shape, width))
            parts[base + ".codes"] = (codes,)
            meta = (a,) if minimum is None else (a, minimum)
            specs[base + ".meta"] = ("F16", (*a.shape, len(meta)))
            parts[base + ".meta"] = meta
    if sum(map(len, parts.values())) != len(header):
        raise ValueError("unmapped vision tensors")
    return specs, parts


def convert(source, output):
    specs, parts = pack(source)

    def chunks(name):
        group = parts[name]
        data = group[0] if len(group) == 1 else np.stack(group, axis=-1)
        yield memoryview(data).cast("B")

    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        candidate = Path(tmp) / output.name
        write(candidate, specs, chunks)
        offsets = open_container(candidate, specs)
        for name, group in parts.items():
            data = np.memmap(
                candidate,
                mode="r",
                dtype=group[0].dtype,
                offset=offsets[name],
                shape=(*group[0].shape, len(group)),
            )
            for i, original in enumerate(group):
                if not np.array_equal(original, data[..., i]):
                    raise ValueError(f"round-trip failed: {name}")
        output.hardlink_to(candidate)
    print(f"Verified {len(parts)} sections, {sum(map(len, parts.values()))} source tensors: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    root = model_dir()
    source = root / "target" / SHARD
    if args.fetch and not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        tmp = source.with_name(SHARD + ".part")
        if tmp.exists() and tmp.stat().st_size > PIN["size"]:
            tmp.unlink()
        if not tmp.exists() or tmp.stat().st_size < PIN["size"]:
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "4",
                    "-C",
                    "-",
                    "-o",
                    str(tmp),
                    f"{ROOT}/{SHARD}",
                ],
                check=True,
            )
        try:
            verify_file(tmp, PIN)
        except ValueError:
            tmp.unlink(missing_ok=True)
            raise
        tmp.rename(source)
    convert(source, root / "glimmer-vision.mi50")
