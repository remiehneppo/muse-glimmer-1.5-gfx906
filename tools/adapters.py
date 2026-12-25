"""Read the three pinned LoRA files without modifying the Meta QAT checkpoint."""

import argparse
import hashlib
import io
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .checkpoint import header, unique
from .reference import BASE, Graph
from .rows import FFN, HIDDEN, LAYERS, Q_ROWS, VOCAB

MANIFEST = Path(__file__).resolve().parents[1] / "docs/results/p7-adapters.json"
PINS = {p["repo"].split("/")[0]: p for p in json.loads(MANIFEST.read_text())}
RANKS = {"AtomicChat": 1, "mrfakename": 2, "meepen": 8}
EMBED = BASE + "embed_tokens"


def coefficient(alpha, rank, strength):
    if type(rank) is not int or rank <= 0:
        raise ValueError("invalid rank")
    for x in (alpha, strength):
        if (
            type(x) not in (float, int)
            or not -3.4028234663852886e38 <= x <= 3.4028234663852886e38
        ):
            raise ValueError("invalid LoRA scale")
    result = strength * alpha / rank if alpha else strength
    if not math.isfinite(result) or abs(result) > float(np.finfo("f4").max):
        raise ValueError("LoRA scale overflow")
    return float(np.float32(result))


def tensor(data, start, shape):
    value = np.frombuffer(data, "<f4", count=math.prod(shape), offset=start).reshape(
        shape
    )
    if not np.isfinite(value).all():
        raise ValueError("non-finite LoRA weights")
    return value


def gguf(data, expected, alpha_key):
    """Strict GGUF v3 subset for the pinned FP32 adapters."""
    stream = io.BytesIO(data)

    def read(size):
        if size > len(data) - stream.tell():
            raise ValueError("truncated GGUF")
        return stream.read(size)

    def number(fmt):
        return struct.unpack("<" + fmt, read(struct.calcsize("<" + fmt)))[0]

    def string():
        return read(number("Q")).decode("utf-8")

    if read(4) != b"GGUF" or number("I") != 3 or number("Q") != len(expected):
        raise ValueError("unexpected GGUF header")
    meta = {}
    for _ in range(number("Q")):
        key, kind = string(), number("I")
        if key in meta:
            raise ValueError("duplicate GGUF key")
        if kind == 8:
            meta[key] = string()
        elif kind == 6:
            meta[key] = number("f")
        elif kind == 4 and key == "general.alignment":
            meta[key] = number("I")
        else:
            raise ValueError("unsupported GGUF metadata")
    alpha = meta.get(alpha_key)
    if (
        meta.get("general.type") != "adapter"
        or meta.get("adapter.type") != "lora"
        or meta.get("general.architecture") != "muse-glimmer"
        or meta.get("general.alignment", 32) != 32
        or type(alpha) is not float
        or not math.isfinite(alpha)
        or {"adapter.lora_alpha", "adapter.lora.alpha"}.intersection(meta)
        != {alpha_key}
    ):
        raise ValueError("unexpected GGUF adapter metadata")
    offsets = {}
    for _ in range(len(expected)):
        key = string()
        if key in offsets or key not in expected or number("I") != 2:
            raise ValueError("invalid GGUF tensor")
        columns, rows = number("Q"), number("Q")
        if (rows, columns) != expected[key] or number("I") != 0:
            raise ValueError("unexpected GGUF shape or type")
        offsets[key] = number("Q")
    start = (stream.tell() + 31) & ~31
    end = 0
    arrays = {}
    for key in sorted(offsets, key=offsets.get):
        offset = offsets[key]
        if offset != (end + 31) & ~31:
            raise ValueError("invalid GGUF tensor offset")
        end = offset + math.prod(expected[key]) * 4
        if start + end > len(data):
            raise ValueError("truncated GGUF tensor")
        arrays[key] = tensor(data, start + offset, expected[key])
    if len(data) - start not in (end, (end + 31) & ~31):
        raise ValueError("unexpected GGUF payload length")
    return arrays, alpha


def peft(data, config, expected):
    c = json.loads(config, object_pairs_hook=unique)
    required = {
        "base_model_name_or_path": "meta-models/Muse-Glimmer-1.5-30B",
        "peft_type": "LORA",
        "r": 8,
        "lora_alpha": 8,
        "bias": "none",
        "use_dora": False,
        "use_rslora": False,
        "fan_in_fan_out": False,
        "target_modules": ["o_proj", "down_proj"],
        "rank_pattern": {},
        "alpha_pattern": {},
    }
    if not isinstance(c, dict) or any(c.get(k) != v for k, v in required.items()):
        raise ValueError("unexpected PEFT config")
    entries = header(
        io.BytesIO(data), len(data), {k: ("F32", list(s)) for k, s in expected.items()}
    )
    return {
        k: tensor(data, start, shape) for k, (start, _, shape) in entries.items()
    }, c["lora_alpha"]


@dataclass(frozen=True)
class Adapter:
    name: str
    rank: int
    alpha: float
    pairs: dict

    def delta(self, module, x, strength=1.0):
        a, b = self.pairs[module]
        scale = coefficient(self.alpha, self.rank, strength)
        if module == EMBED:
            ids = np.asarray(x)
            if (
                ids.dtype.kind not in "iu"
                or ids.ndim != 1
                or not ids.size
                or ids.min() < 0
                or ids.max() >= len(a)
            ):
                raise ValueError("invalid embedding IDs")
            low = a[ids]
        else:
            if (
                x.dtype != np.float32
                or x.ndim != 2
                or x.shape[1] != a.shape[1]
                or not len(x)
                or not np.isfinite(x).all()
            ):
                raise ValueError("expected finite FP32 projection input")
            low = x @ a.T
        out = (low @ b.T) * np.float32(scale)
        if not np.isfinite(out).all():
            raise ValueError("non-finite LoRA result")
        return out


class AdapterGraph(Graph):
    """Opt-in CPU branch. The default Graph never loads any adapter."""

    def __init__(self, source, mode, kernel=None):
        super().__init__(source, mode, kernel)
        self.select(None)

    def select(self, adapter, strength=1.0):
        if adapter is not None:
            coefficient(adapter.alpha, adapter.rank, strength)
        self.adapter = adapter if strength else None
        self.strength = strength
        self.trace.clear()

    def linear(self, name, x):
        out = super().linear(name, x)
        if self.adapter is not None and name in self.adapter.pairs:
            out += self.adapter.delta(name, x, self.strength)
        return out

    def embedding(self, ids):
        out = super().embedding(ids)
        if self.adapter is not None and EMBED in self.adapter.pairs:
            out += self.adapter.delta(EMBED, ids, self.strength)
        return out


def load(root, name):
    pin = PINS[name]
    rank = RANKS[name]

    def verified(filename):
        spec = pin["files"][filename]
        with (Path(root) / name / filename).open("rb") as f:
            data = f.read(spec["bytes"] + 1)
        if (
            len(data) != spec["bytes"]
            or hashlib.sha256(data).hexdigest() != spec["sha256"]
        ):
            raise ValueError(f"wrong length or SHA-256 for {filename}")
        return data

    expected = {}
    keys = {}
    for i in range(LAYERS):
        for suffix, short, width in (
            ("self_attn.o_proj", "attn_output", Q_ROWS),
            ("mlp.down_proj", "ffn_down", FFN),
        ):
            module = f"{BASE}layers.{i}.{suffix}"
            if name == "meepen":
                prefix = "base_model.model." + module
                a, b = (prefix + f".lora_{side}.weight" for side in "AB")
            else:
                a, b = (f"blk.{i}.{short}.weight.lora_{side}" for side in "ab")
            keys[module] = (a, b)
            expected[a] = (rank, width)
            expected[b] = (HIDDEN, rank)
    if name == "AtomicChat":
        a, b = "token_embd.weight.lora_a", "token_embd.weight.lora_b"
        keys[EMBED] = (a, b)
        expected[a] = (VOCAB, rank)
        expected[b] = (HIDDEN, rank)
    if name == "meepen":
        arrays, alpha = peft(
            verified("adapter_model.safetensors"),
            verified("adapter_config.json"),
            expected,
        )
    else:
        key = "adapter.lora_alpha" if name == "AtomicChat" else "adapter.lora.alpha"
        arrays, alpha = gguf(verified(next(iter(pin["files"]))), expected, key)
    return Adapter(
        name,
        rank,
        alpha,
        {module: (arrays[a], arrays[b]) for module, (a, b) in keys.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for name in PINS:
        adapter = load(args.root, name)
        print(name, adapter.rank, adapter.alpha, len(adapter.pairs))
