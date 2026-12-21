"""T18 diagnostic: last logits of the same IDs, KV and native CPU rounding."""

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .index import SHA
from .reference import SHARD_ROWS
from .trace import read_trace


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
    parser.add_argument(
        "--trace", action="store_true", help="check layer tensors and device greedy"
    )
    args = parser.parse_args()
    with np.load(args.fixture / "blocks.npz") as fixture:
        if not fixture["native"] or fixture["sha"] != SHA:
            parser.error("expected a --native fixture for the pinned GGUF")
        kv = str(fixture["kv"])
        if kv not in ("P1", "QG", "Q"):
            parser.error("unknown fixture KV mode")
        ids = fixture["ids"]
        if (
            ids.ndim != 1
            or not 1 <= len(ids) <= 1048576
            or ids.dtype.kind not in "iu"
            or np.any((ids < 0) | (ids >= 202048))
        ):
            parser.error("bad fixture IDs")
    with np.load(args.fixture / f"head-{(len(ids) - 1) // SHARD_ROWS}.npz") as head:
        logits = head["logits"]
        if logits.shape != ((len(ids) - 1) % SHARD_ROWS + 1, 202048):
            parser.error("wrong shape for final logits shard")
        ref = logits[-1]
    chunk = min(len(ids), args.chunk)
    if not 1 <= chunk <= 512:
        parser.error("invalid chunk")
    cmd = [
        args.engine,
        args.model,
        "trace" if args.trace else "logits",
        str(len(ids)),
        str(chunk),
        kv,
    ]
    prompt = " ".join(map(str, ids)).encode()
    if args.trace:
        with (
            tempfile.TemporaryFile() as source,
            np.load(args.fixture / "blocks.npz") as fixture,
        ):
            source.write(prompt)
            source.seek(0)
            with subprocess.Popen(cmd, stdin=source, stdout=subprocess.PIPE) as proc:
                try:
                    observed = read_trace(proc.stdout, fixture, chunk)
                except BaseException:
                    proc.kill()
                    raise
                if proc.wait():
                    raise subprocess.CalledProcessError(proc.returncode, cmd)
    else:
        run = subprocess.run(cmd, input=prompt, stdout=subprocess.PIPE, check=True)
        observed = np.frombuffer(run.stdout, dtype="<f4")
    compare(ref, observed)


if __name__ == "__main__":
    main()
