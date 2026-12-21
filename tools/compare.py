"""T18 diagnostic: last logits of the same IDs, KV and native CPU rounding."""

import argparse
import subprocess
from pathlib import Path

import numpy as np

from .index import SHA
from .reference import SHARD_ROWS


def compare(reference, observed):
    if (
        reference.shape != observed.shape
        or not np.isfinite(observed).all()
        or not np.isfinite(reference).all()
    ):
        raise ValueError("invalid logit shape or values")
    a, b = reference.astype("f8"), observed.astype("f8")
    distance = np.linalg.norm(a) * np.linalg.norm(b)
    print(
        "max_abs",
        abs(a - b).max(),
        "cosine",
        a @ b / distance if distance else "undefined",
        "cpu_id",
        a.argmax(),
        "gpu_id",
        b.argmax(),
    )
    np.testing.assert_allclose(b, a, atol=1e-4, rtol=1e-4, equal_nan=False)
    if a.argmax() != b.argmax():
        raise ValueError("greedy mismatch")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--engine", default="build-hip/muse")
    parser.add_argument("--chunk", type=int, default=1)
    args = parser.parse_args()
    with np.load(args.fixture / "blocks.npz") as fixture:
        if not fixture["native"] or fixture["sha"] != SHA:
            parser.error("expected a --native fixture for the pinned GGUF")
        kv = str(fixture["kv"])
        if kv not in ("P1", "QG", "Q"):
            parser.error("unknown fixture KV mode")
        ids = fixture["ids"]
    with np.load(args.fixture / f"head-{(len(ids) - 1) // SHARD_ROWS}.npz") as head:
        ref = head["logits"][-1]
    chunk = min(len(ids), args.chunk)
    run = subprocess.run(
        [args.engine, args.model, "logits", str(len(ids)), str(chunk), kv],
        input=" ".join(map(str, ids)).encode(),
        stdout=subprocess.PIPE,
        check=True,
    )
    compare(ref, np.frombuffer(run.stdout, dtype="<f4"))


if __name__ == "__main__":
    main()
