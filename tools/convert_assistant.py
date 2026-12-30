"""Validate, convert, and reverse-verify the pinned DFlash-2 assistant checkpoint (.mi50)."""

import argparse
import json
import math
import mmap
import os
import struct
import tempfile
from pathlib import Path

import numpy as np

from .checkpoint import unique, verify_file
from .container import open_container, write
from .fetch_assistant import PIN, REVISION
from .quant import deinterleave, interleave

EXPECTED_TAPS = [1, 13, 25, 37, 49]
NUM_LAYERS = 5
BLOCK_ROWS = 512
SAFETENSORS_DTYPES = {"U8": ("U8", np.dtype("<u1")), "F16": ("F16", np.dtype("<f2")), "BF16": ("BF16", np.dtype("<u2"))}


def validate_config(root: Path, target_cfg: dict | None = None):
    for name, spec in PIN["files"].items():
        p = root / name
        if not p.exists():
            raise FileNotFoundError(f"missing assistant file: {p}")
        verify_file(p, spec)

    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    quant_cfg = json.loads((root / "packed_quant_config.json").read_text(encoding="utf-8"))
    df = cfg.get("dflash_config", {})

    if cfg.get("architectures") != ["DFlash2DraftModel"]:
        raise ValueError(f"unexpected assistant architecture: {cfg.get('architectures')}")
    if quant_cfg.get("target") != "Muse-Glimmer-1.5-30B-INT4":
        raise ValueError(f"unexpected assistant target name: {quant_cfg.get('target')}")
    if cfg.get("vocab_size") != 202048 or cfg.get("hidden_size") != 6656:
        raise ValueError("assistant vocab_size/hidden_size mismatch")
    if cfg.get("num_hidden_layers") != NUM_LAYERS or cfg.get("num_target_layers") != 52:
        raise ValueError("assistant layer count mismatch")
    if df.get("target_layer_ids") != EXPECTED_TAPS:
        raise ValueError(f"unexpected target_layer_ids: {df.get('target_layer_ids')}")
    if df.get("block_size") != 16 or df.get("selector_top_k") != 16 or df.get("selector_rank") != 256:
        raise ValueError("unexpected DFlash-2 block/selector parameters")
    if df.get("conv_kernel_size") != 2 or df.get("conv_group_size") != 16:
        raise ValueError("unexpected DFlash-2 conv parameters")

    if target_cfg is not None:
        t_text = target_cfg.get("text_config", target_cfg)
        if t_text.get("vocab_size") != cfg.get("vocab_size"):
            raise ValueError("target/assistant vocab_size mismatch")
        if t_text.get("hidden_size") != cfg.get("hidden_size"):
            raise ValueError("target/assistant hidden_size mismatch")
        if t_text.get("num_hidden_layers") != cfg.get("num_target_layers"):
            raise ValueError("target/assistant num_target_layers mismatch")
    return cfg, quant_cfg


class AssistantSafetensors:
    def __init__(self, path: Path):
        self.path = path
        self._file = path.open("rb")
        self._mm: mmap.mmap | None = None
        try:
            self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            if len(self._mm) < 8:
                raise ValueError("file too short for header length")
            hdr_len = struct.unpack_from("<Q", self._mm, 0)[0]
            if not 0 < hdr_len <= (1 << 20) or 8 + hdr_len > len(self._mm):
                raise ValueError(f"invalid header length: {hdr_len}")
            self.data_start = 8 + hdr_len
            raw = json.loads(
                bytes(self._mm[8 : 8 + hdr_len]).decode("utf-8"), object_pairs_hook=unique
            )
            if not isinstance(raw, dict):
                raise ValueError("header must be a JSON object")
            self.entries = {k: v for k, v in raw.items() if k != "__metadata__"}
            w4_count = sum(1 for k in self.entries if k.endswith(".weight_packed"))
            bf16_count = sum(1 for v in self.entries.values() if v["dtype"] == "BF16")
            if w4_count != 36 or bf16_count != 45 or len(self.entries) != 153:
                raise ValueError(
                    f"unexpected assistant tensor counts: w4={w4_count}, bf16={bf16_count}, total={len(self.entries)}"
                )
        except Exception:
            self.close()
            raise

    def close(self):
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if not self._file.closed:
            self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def array(self, name: str) -> np.ndarray:
        meta = self.entries[name]
        if not isinstance(meta, dict):
            raise ValueError(f"invalid metadata for {name}")
        offsets = meta.get("data_offsets")
        if not isinstance(offsets, (list, tuple)) or len(offsets) != 2:
            raise ValueError(f"invalid data_offsets for {name}: {offsets!r}")
        off0, off1 = offsets
        if (
            type(off0) is not int
            or type(off1) is not int
            or not 0 <= off0 <= off1
            or self.data_start + off1 > len(self._mm)
        ):
            raise ValueError(f"invalid data_offsets for {name}: {(off0, off1)}")
        shape = meta.get("shape")
        if (
            not isinstance(shape, (list, tuple))
            or not shape
            or any(type(d) is not int or d <= 0 for d in shape)
        ):
            raise ValueError(f"invalid shape for {name}: {shape!r}")
        dtype_name = meta.get("dtype")
        if dtype_name not in SAFETENSORS_DTYPES:
            raise ValueError(f"invalid dtype for {name}: {dtype_name!r}")
        _, dt = SAFETENSORS_DTYPES[dtype_name]
        if (off1 - off0) != math.prod(shape) * dt.itemsize:
            raise ValueError(f"invalid data_offsets for {name}: {(off0, off1)}")
        arr = np.frombuffer(self._mm, dtype=dt, count=(off1 - off0) // dt.itemsize, offset=self.data_start + off0)
        return arr.reshape(shape)

    def rows(self, name: str, first: int, count: int) -> np.ndarray:
        if type(first) is not int or type(count) is not int or first < 0 or count < 1:
            raise ValueError(f"invalid row range: first={first!r}, count={count!r}")
        arr = self.array(name)
        if first + count > arr.shape[0]:
            raise ValueError(f"invalid row range: first={first!r}, count={count!r}")
        return np.array(arr[first : first + count], copy=True)


def plan(st: AssistantSafetensors):
    specs = {}
    sources = {}

    def matrix(dest: str, *branches: str):
        rows = sum(st.entries[b + ".weight_packed"]["shape"][0] for b in branches)
        width = st.entries[branches[0] + ".weight_packed"]["shape"][1]
        specs[dest + ".codes"] = ("U8", (rows, width))
        specs[dest + ".meta"] = ("F16", (rows, width // 128, 2))
        sources[dest + ".codes"] = sources[dest + ".meta"] = branches

    matrix("fc", "fc")
    for i in range(NUM_LAYERS):
        p = f"layers.{i}."
        attn = p + "self_attn."
        mlp = p + "mlp."
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            matrix(attn + proj, attn + proj)
        matrix(mlp + "gate_up", mlp + "gate_proj", mlp + "up_proj")
        matrix(mlp + "down_proj", mlp + "down_proj")

    for name, meta in st.entries.items():
        if meta["dtype"] == "BF16":
            specs[name] = ("BF16", tuple(meta["shape"]))
            sources[name] = (name,)
    return specs, sources


def batches(st: AssistantSafetensors, section: str, branches: tuple[str, ...]):
    if not (section.endswith(".codes") or section.endswith(".meta")):
        yield (np.array(st.array(branches[0]), copy=True),)
        return
    paired = len(branches) == 2
    n = st.entries[branches[0] + ".weight_packed"]["shape"][0]
    for first in range(0, n, BLOCK_ROWS):
        count = min(BLOCK_ROWS, n - first)
        if section.endswith(".codes"):
            yield tuple(st.rows(b + ".weight_packed", first, count) for b in branches)
        else:
            yield tuple(
                np.stack(
                    [st.rows(b + ".weight_" + s, first, count) for s in ("scale", "offset")],
                    axis=-1,
                )
                for b in branches
            )


def chunks(st: AssistantSafetensors, section: str, branches: tuple[str, ...]):
    for parts in batches(st, section, branches):
        data = parts[0]
        if len(parts) == 2:
            data = np.stack(parts, axis=1).reshape(-1, *data.shape[1:])
        if section.endswith(".codes"):
            data = interleave(data)
        yield memoryview(data).cast("B")


def verify_container_bytes(st: AssistantSafetensors, out_path: Path, specs: dict, sources: dict):
    offsets = open_container(out_path, specs, revision=REVISION)
    checked_tensors = 0
    with out_path.open("rb") as stream:
        for section, branches in sources.items():
            stream.seek(offsets[section])
            for parts in batches(st, section, branches):
                ref = parts[0]
                expected_nbytes = ref.nbytes * len(parts)
                raw = stream.read(expected_nbytes)
                if len(raw) != expected_nbytes:
                    raise ValueError(f"truncated read in {section}")
                data = np.frombuffer(raw, ref.dtype).reshape(-1, *ref.shape[1:])
                if section.endswith(".codes"):
                    data = deinterleave(data)
                if section.endswith(".meta"):
                    if not (np.isfinite(data).all() and np.all(data[..., 0] > 0)):
                        raise ValueError(f"non-finite or non-positive F16 meta in {section}")
                elif not section.endswith(".codes"):
                    if np.any((data & np.uint16(0x7F80)) == np.uint16(0x7F80)):
                        raise ValueError(f"non-finite BF16 values in {section}")
                if len(parts) == 2:
                    if not (
                        np.array_equal(
                            np.ascontiguousarray(data[0::2]).view("u1"),
                            np.ascontiguousarray(parts[0]).view("u1"),
                        )
                        and np.array_equal(
                            np.ascontiguousarray(data[1::2]).view("u1"),
                            np.ascontiguousarray(parts[1]).view("u1"),
                        )
                    ):
                        raise ValueError(f"paired mismatch in {section}")
                else:
                    if not np.array_equal(
                        np.ascontiguousarray(data).view("u1"),
                        np.ascontiguousarray(parts[0]).view("u1"),
                    ):
                        raise ValueError(f"byte mismatch in {section}")
            dtype, shape = specs[section]
            expected_section_bytes = math.prod(shape) * (1 if dtype == "U8" else 2)
            if stream.tell() - offsets[section] != expected_section_bytes:
                raise ValueError(f"incomplete comparison of {section}")
            checked_tensors += 1
    return checked_tensors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target-config", type=Path, default=Path(".local/target/config.json"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    target_cfg = (
        json.loads(args.target_config.read_text(encoding="utf-8"))
        if args.target_config.exists()
        else None
    )
    validate_config(args.source, target_cfg)
    with AssistantSafetensors(args.source / "model.safetensors") as st:
        specs, sources = plan(st)
        if not args.verify_only:
            if args.output.exists():
                raise FileExistsError(f"output already exists: {args.output}")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
                candidate = Path(tmp) / args.output.name
                write(candidate, specs, lambda s: chunks(st, s, sources[s]), revision=REVISION)
                checked = verify_container_bytes(st, candidate, specs, sources)
                args.output.hardlink_to(candidate)
        else:
            checked = verify_container_bytes(st, args.output, specs, sources)
    print(f"verified {args.output} ({checked} sections, revision={REVISION}, 36 W4 + 45 BF16 exact)")


if __name__ == "__main__":
    main()
