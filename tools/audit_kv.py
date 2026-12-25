"""Check Q4 KV packing against the pinned recipe evaluated on PyTorch CPU."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .checkpoint import verify
from .kv import dequantize, quantize


def audit(root):
    filename = "qat_quantization_spec.json"
    verify(root, [filename])
    spec = json.loads((root / filename).read_text())["kv_cache"]
    if (spec["group_size"], spec["bits"], spec["layer_indices"]) != (
        32,
        4,
        list(range(3, 52, 4)),
    ):
        raise ValueError("unexpected KV recipe")
    x = np.random.default_rng(906).normal(size=(8, 2, 128)).astype("f4")
    edge = np.zeros((1, 2, 128), "f4")
    edge[0, 0, 32:64] = -2
    edge[0, 0, 64:96] = 3
    edge[0, 0, 96:101] = [0, 0.5, 1.5, 2.5, 15]
    edge[0, 1, 31:33] = [100, -100]
    edge[0, 1, 64] = 2**-24
    x = np.concatenate([x, edge])
    data = torch.from_numpy(x).reshape(-1, 32)
    lo, hi = data.amin(1, keepdim=True), data.amax(1, keepdim=True)
    span = torch.where(hi > lo, hi - lo, hi.abs())
    scale = (span / 15).clamp_min(2**-24).half()
    offset = (lo / scale.float()).half()
    codes = (data / scale.float() - offset.float()).round().clamp(0, 15).byte()
    packed, s, o = quantize(x)
    np.testing.assert_array_equal(
        packed.reshape(-1, 16), (codes[:, ::2] | (codes[:, 1::2] << 4)).numpy()
    )
    for actual, expected in ((s, scale), (o, offset)):
        np.testing.assert_array_equal(
            actual.reshape(-1).view("u2"), expected.numpy().reshape(-1).view("u2")
        )
    y = dequantize(packed, s, o)
    ref = ((codes.float() + offset.float()) * scale.float()).numpy().reshape(x.shape)
    np.testing.assert_array_equal(y, ref)
    if packed.nbytes + s.nbytes + o.nbytes != 20 * s.size:
        raise ValueError("unexpected bytes per group")
    diff = y[:-1] - x[:-1]
    print(
        f"{s.size} groups matched, random relative L2={np.linalg.norm(diff) / np.linalg.norm(x[:-1]):.6g}, max_abs={np.max(abs(diff)):.6g}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    audit(parser.parse_args().root)
