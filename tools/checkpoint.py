"""Offline verification and bounded row access for the pinned Meta text checkpoint."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

PIN = json.loads(Path(__file__).with_name("target.json").read_text())
REVISION = PIN["revision"]
SHARDS = tuple(f"model-{i:05d}-of-00004.safetensors" for i in range(1, 4))
TOKENIZER = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")


def trace_source():
    return json.dumps(
        {
            "checkpoint": "meta-models/Muse-Glimmer-1.5-30B-INT4",
            "revision": REVISION,
            "sha256": {k: v["sha256"] for k, v in PIN["files"].items()},
        },
        sort_keys=True,
    )


def verify(root, names):
    for name in names:
        verify_file(root / name, PIN["files"][name])


def verify_file(path, expected):
    name = path.name
    if path.stat().st_size != expected["size"]:
        raise ValueError(f"wrong length: {name}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected["sha256"]:
        raise ValueError(f"wrong SHA256 or revision: {name}")


def schema():
    result = {}

    def matrix(name, n, k):
        result[name + ".weight_packed"] = ("U8", [n, k // 2])
        for key in ("scale", "offset"):
            result[name + ".weight_" + key] = ("F16", [n, k // 256])

    base = "model.language_model."
    matrix("lm_head", 202048, 6656)
    matrix(base + "embed_tokens", 202048, 6656)
    result[base + "norm.weight"] = ("BF16", [6656])
    for i in range(52):
        prefix = f"{base}layers.{i}."
        for norm in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
            result[prefix + norm + "_layernorm.weight"] = ("BF16", [6656])
        for key, n in (("q", 4096), ("gate", 4096), ("k", 256), ("v", 256)):
            matrix(prefix + "self_attn." + key + "_proj", n, 6656)
        matrix(prefix + "self_attn.o_proj", 6656, 4096)
        for key in ("gate", "up"):
            matrix(prefix + "mlp." + key + "_proj", 19968, 6656)
        matrix(prefix + "mlp.down_proj", 6656, 19968)
    return result


def metadata(root):
    verify(root, PIN["files"].keys() - set(SHARDS))

    def load(name):
        return json.loads((root / (name + ".json")).read_text())

    config = load("config")["text_config"]
    generation = load("generation_config")
    packed = load("packed_quant_config")
    recipe = load("qat_quantization_spec")
    if (
        config["num_hidden_layers"],
        config["hidden_size"],
        config["vocab_size"],
        generation["eos_token_id"],
        packed["language_model"]["num_modules"],
        recipe["exported_weight_dtype"],
    ) != (52, 6656, 202048, [200001, 200008], 418, "packed_int4"):
        raise ValueError("unexpected target configuration")
    index = load("model.safetensors.index")["weight_map"]
    text = {k: v for k, v in index.items() if v in SHARDS}
    if text.keys() != schema().keys():
        raise ValueError("text index mismatch")
    return text


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate header field")
    return result


def header(stream, size, expected):
    length = int.from_bytes(stream.read(8), "little")
    start = 8 + length
    if not 0 < length <= 1 << 20 or start > size:
        raise ValueError("invalid header length")
    data = json.loads(stream.read(length), object_pairs_hook=unique)
    if not isinstance(data, dict) or not data:
        raise ValueError("expected header object")
    data.pop("__metadata__", None)
    if data.keys() != expected.keys():
        raise ValueError("unexpected tensor names")
    ranges = []
    result = {}
    for name, (dtype, shape) in expected.items():
        item = data[name]
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("data_offsets"), list)
            or len(item["data_offsets"]) != 2
        ):
            raise ValueError(name)
        a, b = item["data_offsets"]
        if (
            item.get("dtype") != dtype
            or item.get("shape") != shape
            or any(type(dim) is not int for dim in item["shape"])
            or type(a) is not int
            or type(b) is not int
            or b - a
            != math.prod(shape) * {"U8": 1, "F16": 2, "BF16": 2, "F32": 4}[dtype]
        ):
            raise ValueError(name)
        ranges.append((a, b))
        result[name] = (start + a, dtype, shape)
    cursor = 0
    for a, b in sorted(ranges):
        if a != cursor or start + b > size:
            raise ValueError("invalid tensor range")
        cursor = b
    if cursor + start != size:
        raise ValueError("wrong payload length")
    return result


class Checkpoint:
    def __init__(self, root):
        index = metadata(root)
        specs = schema()
        self.entries = {}
        for shard in SHARDS:
            path = root / shard
            expected = {k: specs[k] for k, v in index.items() if v == shard}
            with path.open("rb") as f:
                entries = header(f, path.stat().st_size, expected)
            for name, entry in entries.items():
                self.entries[name] = (path, *entry)

        verify(root, SHARDS)

    def rows(self, name, first, count):
        path, start, kind, shape = self.entries[name]
        if first < 0 or count < 1 or first + count > shape[0]:
            raise ValueError("invalid row range")
        dtype = np.dtype({"BF16": "<u2", "F16": "<f2", "U8": "u1"}[kind])
        stride = math.prod(shape[1:]) * dtype.itemsize
        with path.open("rb") as f:
            f.seek(start + first * stride)
            data = f.read(count * stride)
        return np.frombuffer(data, dtype).reshape(count, *shape[1:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    if args.metadata_only:
        print(f"{len(metadata(args.root))} text tensors, shards unverified")
    else:
        Checkpoint(args.root)
        print(json.dumps(PIN, indent=2))
