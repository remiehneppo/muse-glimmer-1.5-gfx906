"""Read only text shard headers and a 64-row sample from the pinned Meta target."""

import json
from urllib.request import Request, urlopen

import numpy as np

from .quant import activation, interleave, project

REVISION = "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"
ROOT = f"https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/resolve/{REVISION}"


def read(shard, start, size):
    url = f"{ROOT}/model-{shard:05d}-of-00004.safetensors"
    span = f"{start}-{start + size - 1}"
    with urlopen(Request(url, headers={"Range": f"bytes={span}"}), timeout=30) as response:
        if response.status != 206 or not response.headers.get("Content-Range", "").startswith(
            f"bytes {span}/"
        ):
            raise ValueError("server did not honor byte range")
        data = response.read(size + 1)
        if len(data) != size:
            raise ValueError("unexpected range length")
        return data


def headers():
    tensors = {}
    for shard in (1, 2, 3):
        data = read(shard, 0, 262144)
        size = int.from_bytes(data[:8], "little")
        for name, tensor in json.loads(data[8 : 8 + size]).items():
            if name == "__metadata__":
                continue
            if name in tensors:
                raise ValueError(f"duplicate tensor {name}")
            tensor["shard"] = shard
            tensor["start"] = 8 + size + tensor["data_offsets"][0]
            tensors[name] = tensor
    prefixes = [name.removesuffix("weight_packed") for name in tensors if name.endswith("weight_packed")]
    if len(prefixes) != 418 or len(tensors) != 1463:
        raise ValueError("unexpected text tensor count")
    for prefix in prefixes:
        w = tensors[prefix + "weight_packed"]
        n, half_k = w["shape"]
        if w["dtype"] != "U8" or half_k % 128:
            raise ValueError(prefix)
        for key in ("weight_scale", "weight_offset"):
            meta = tensors[prefix + key]
            if meta["dtype"] != "F16" or meta["shape"] != [n, half_k // 128]:
                raise ValueError(prefix + key)
    return tensors


def main():
    tensors = headers()

    def rows(key):
        t = tensors["model.language_model.layers.0.mlp.gate_proj.weight_" + key]
        dtype = np.dtype("u1" if key == "packed" else "<f2")
        size = 64 * t["shape"][1] * dtype.itemsize
        return np.frombuffer(read(t["shard"], t["start"], size), dtype).reshape(64, -1)

    packed, scale, offset = map(rows, ("packed", "scale", "offset"))
    native = interleave(packed)
    words = native.reshape(-1, 4)
    codes = np.stack((packed & 15, packed >> 4), -1).reshape(64, -1)
    restored = np.concatenate((words & 15, words >> 4), 1).reshape(64, -1)
    np.testing.assert_array_equal(codes, restored)

    x = np.random.default_rng(906).normal(size=(8, 6656)).astype("f4")
    a, sx = activation(x)
    dense = (codes.astype("f8") + offset.repeat(256, axis=1)) * scale.repeat(256, axis=1)
    expected = (a.astype("f8") * sx) @ dense.T
    error = np.linalg.norm(project(native, scale, offset, x) - expected) / np.linalg.norm(expected)
    if not error < 1e-5:
        raise ValueError(f"relative L2 error {error}")
    print(f"{REVISION} tensors={len(tensors)} sample_codes={codes.size} relative_l2={error:.3g}")


if __name__ == "__main__":
    main()
