"""Explicit online step for small pinned test data. Inference never calls this module."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path

from .chat import HASHES
from .index import read_index
from .reference import IDS

GGUF = (
    "https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/"
    "ed6648bec6218743a833b54606b4ab8a6fce0d87/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
)
FRONTEND = (
    "https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B/resolve/"
    "a3695f989bc94d62ae63c59293f28e53c0a186de/"
)
KV_HASH = "8eca12a3ce2401eca006fd84fb8e8368838a400a78489ba3aac581ff844e0b07"
FFN_HASH = "ef78adf09a95794f3e05ada8f32a916106e97e3b6716b8366754e79bf08a207a"


def fetch(url, limit, offset=None):
    cmd = ["curl", "-fsSL", "--retry", "3", "--max-filesize", str(limit)]
    if offset is not None:
        cmd.extend(["-r", f"{offset}-{offset + limit - 1}"])
    return subprocess.check_output([*cmd, url])


def samples():
    table = read_index()
    block = {
        k: table[f"blk.0.{k}.weight"][2:]
        for k in ["attn_norm", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm"]
    }
    emb = table["token_embd.weight"][2]
    kv = list(block.values()) + [(emb + 3744 * i, 3744) for i in IDS]
    ffn = [
        (table[f"blk.0.ffn_{role}.weight"][2], n)
        for role, n in [("gate", 3744), ("up", 3744), ("down", 22464)]
    ]
    return [("kv.bin", KV_HASH, kv), ("ffn.bin", FFN_HASH, ffn)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", type=Path, help="extract ranges from a local file")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    for name, digest, ranges in [(k, v, []) for k, v in HASHES.items()] + samples():
        path = args.folder / name
        if path.exists():
            data = path.read_bytes()
        elif not ranges:
            data = fetch(FRONTEND + name, 32 << 20)
        elif args.model:
            with args.model.open("rb") as f:
                data = b"".join(os.pread(f.fileno(), n, pos) for pos, n in ranges)
        else:
            data = b"".join(fetch(GGUF, n, pos) for pos, n in ranges)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"SHA256 mismatch for {name}")
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
        print(name, digest)


if __name__ == "__main__":
    main()
