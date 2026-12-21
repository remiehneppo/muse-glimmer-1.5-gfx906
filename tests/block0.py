"""Reproduce the short block 0 experiment independently of the full-model loader."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from tools.index import read_index
from tools.reference import IDS, block, dequant, rms

PREFIX_BYTES = 1_798_370_400
PREFIX_HASH = "9bbaab2d65c9cc1e86453e2b16736cf51604cd48dea11fea05e2498428f1e3f6"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("gguf", type=Path)
    args = parser.parse_args()
    with args.gguf.open("rb") as f:
        data = np.memmap(f, mode="r", dtype="u1", shape=(PREFIX_BYTES,))
        if hashlib.sha256(data).hexdigest() != PREFIX_HASH:
            raise ValueError("block 0 experiment prefix mismatch")
        weights = {}
        for name, (k, n, pos, length) in read_index().items():
            if name == "token_embd.weight" or name.startswith("blk.0."):
                raw = data[pos : pos + length]
                weights[name[:-7]] = raw.view("<f4") if n == 1 else raw.reshape(n, k // 256, 144)
        outputs = []
        for native in (False, True):
            save = {}
            x = rms(dequant(weights["token_embd"][IDS]))
            block(weights, 0, x, native, save)
            outputs.append(save)
        for role in ("q", "k", "v", "b", "z", "x"):
            a, b = (s["blk.0." + role].ravel().astype("f8") for s in outputs)
            distance = np.linalg.norm(a - b) / np.linalg.norm(a)
            cosine = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
            if not np.isfinite([distance, cosine]).all():
                raise ValueError("invalid block 0 output")
            print(f"{role} relative_l2={distance:.9f} cosine={cosine:.9f}")


if __name__ == "__main__":
    main()
