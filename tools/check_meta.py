"""Check text shard headers and projection samples from the pinned Meta target."""

import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

import numpy as np

from .checkpoint import PIN, REVISION, SHARDS, header, schema
from .decode import decode_fp64
from .quant import activation, deinterleave, interleave, project

ROOT = (
    f"https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/resolve/{REVISION}"
)


def read(shard, start, size):
    url = f"{ROOT}/model-{shard:05d}-of-00004.safetensors"
    span = f"{start}-{start + size - 1}"
    with urlopen(
        Request(url, headers={"Range": f"bytes={span}"}), timeout=30
    ) as response:
        if response.status != 206 or not response.headers.get(
            "Content-Range", ""
        ).startswith(f"bytes {span}/"):
            raise ValueError("server did not honor byte range")
        data = response.read(size + 1)
        if len(data) != size:
            raise ValueError("unexpected range length")
        return data


def headers():
    specs = schema()
    tensors = {}
    for shard, filename in enumerate(SHARDS, 1):
        data = read(shard, 0, 262144)
        length = int.from_bytes(data[:8], "little")
        names = json.loads(data[8 : 8 + length]).keys() - {"__metadata__"}
        if names & tensors.keys() or not names <= specs.keys():
            raise ValueError("duplicate or unknown tensor")
        entries = header(
            io.BytesIO(data),
            PIN["files"][filename]["size"],
            {k: specs[k] for k in names},
        )
        for name, (start, _, shape) in entries.items():
            tensors[name] = {"shard": shard, "start": start, "shape": shape}
    if tensors.keys() != specs.keys():
        raise ValueError("missing text tensors")
    return tensors


def sample(tensors, prefix, count, last=False):
    def rows(key):
        t = tensors[prefix + ".weight_" + key]
        dtype = np.dtype("u1" if key == "packed" else "<f2")
        n, width = t["shape"]
        stride = width * dtype.itemsize
        start = t["start"] + ((n - count) * stride if last else 0)
        return np.frombuffer(read(t["shard"], start, count * stride), dtype).reshape(
            count, width
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        packed, scale, offset = pool.map(rows, ("packed", "scale", "offset"))
    native = interleave(packed)
    np.testing.assert_array_equal(deinterleave(native), packed)
    k = packed.shape[1] * 2
    x = np.random.default_rng(906).normal(size=(8, k)).astype("f4")
    a, sx = activation(x)
    expected = (a.astype("f8") * sx) @ decode_fp64(packed, scale, offset).T
    error = np.linalg.norm(
        project(native, scale, offset, x) - expected
    ) / np.linalg.norm(expected)
    if not error < 1e-5:
        raise ValueError(f"{prefix} relative L2 error {error}")
    print(f"{prefix} sample_codes={packed.size * 2} relative_l2={error:.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-shapes", action="store_true")
    args = parser.parse_args()
    tensors = headers()
    print(f"{REVISION} tensors={len(tensors)}")
    base = "model.language_model.layers.0."
    sample(tensors, base + "mlp.gate_proj", 64)
    if args.all_shapes:
        for name in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.o_proj",
            "mlp.down_proj",
        ):
            sample(tensors, base + name, 4, last=True)
        sample(tensors, "lm_head", 4, last=True)


if __name__ == "__main__":
    main()
