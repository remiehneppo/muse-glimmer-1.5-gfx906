"""Pack the pinned fourth shard into a lossless, group-major MI50 vision container."""

import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .checkpoint import unique, verify_file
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
    file_size = source.stat().st_size
    with source.open("rb") as f:
        raw_size = f.read(8)
        if len(raw_size) != 8:
            raise ValueError("truncated safetensors header length")
        size = int.from_bytes(raw_size, "little")
        if not (0 < size <= (1 << 20) and 8 + size <= file_size):
            raise ValueError("invalid safetensors header length")
        header = json.loads(f.read(size), object_pairs_hook=unique)
    if not isinstance(header, dict):
        raise ValueError("invalid safetensors header")
    header.pop("__metadata__", None)
    arrays = {}
    mapped = np.memmap(source, mode="r", dtype="u1")
    for name, desc in header.items():
        if not isinstance(desc, dict):
            raise ValueError("invalid tensor descriptor")
        dtype_map = {"BF16": "<u2", "F16": "<u2", "U8": "u1", "I8": "u1"}
        dtype_name = desc.get("dtype")
        if not isinstance(dtype_name, str) or dtype_name not in dtype_map:
            raise ValueError("invalid tensor dtype")
        dtype = dtype_map[dtype_name]
        offsets = desc.get("data_offsets")
        if (
            not isinstance(offsets, (list, tuple))
            or len(offsets) != 2
            or any(type(off) is not int for off in offsets)
        ):
            raise ValueError("invalid tensor data_offsets")
        off0, off1 = offsets
        if not (0 <= off0 <= off1 and 8 + size + off1 <= file_size):
            raise ValueError("tensor data_offsets out of bounds")
        shape = desc.get("shape")
        if not isinstance(shape, (list, tuple)) or any(
            type(dim) is not int or dim <= 0 for dim in shape
        ):
            raise ValueError("invalid tensor shape")
        if (off1 - off0) != math.prod(shape) * np.dtype(dtype).itemsize:
            raise ValueError("tensor data length does not match shape and dtype")
        arrays[name] = np.ndarray(
            buffer=mapped,
            dtype=dtype,
            shape=tuple(shape),
            offset=8 + size + off0,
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
                    "--connect-timeout",
                    "30",
                    "--speed-limit",
                    "1024",
                    "--speed-time",
                    "90",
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
