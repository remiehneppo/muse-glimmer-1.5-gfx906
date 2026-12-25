"""Compare two logit fixtures on the same next-token targets, one shard at a time."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

SHARD_ROWS = 16


def metadata(folder):
    with np.load(folder / "blocks.npz") as f:
        source = str(f["source"])
        if not source or not str(f["mode"]):
            raise ValueError("missing checkpoint revision or mode")
        ids = f["ids"]
        if (
            ids.ndim != 1
            or len(ids) < 2
            or ids.dtype.kind not in "iu"
            or np.any((ids < 0) | (ids >= 202048))
        ):
            raise ValueError("expected at least two valid IDs")
        return ids, {"source": source, "mode": str(f["mode"])}


def shard(folder, start, ids):
    with np.load(folder / f"head-{start // SHARD_ROWS}.npz") as f:
        logits = f["logits"]
        nll = f["nll"]
    rows = min(SHARD_ROWS, len(ids) - start)
    count = min(rows, len(ids) - start - 1)
    if (
        logits.shape != (rows, 202048)
        or not np.isfinite(logits).all()
        or nll.shape != (count,)
    ):
        raise ValueError("invalid logits or NLL shape")
    x = logits[:count].astype("f8")
    targets = ids[start + 1 : start + 1 + count]
    expected = np.logaddexp.reduce(x, axis=1) - x[np.arange(count), targets]
    if not np.allclose(nll, expected, atol=1e-8, rtol=1e-8):
        raise ValueError("NLL inconsistent with next IDs")
    return x, expected.sum()


def score(reference, candidate):
    ids, base = metadata(reference)
    other, mode = metadata(candidate)
    if not np.array_equal(ids, other):
        raise ValueError("different token sequences")
    n = len(ids) - 1
    cosine = matches = overlap = loss_a = loss_b = 0.0
    first = None
    for start in range(0, len(ids), SHARD_ROWS):
        a, la = shard(reference, start, ids)
        b, lb = shard(candidate, start, ids)
        loss_a += la
        loss_b += lb
        for j, (x, y) in enumerate(zip(a, b, strict=True)):
            norm = np.linalg.norm(x) * np.linalg.norm(y)
            if not norm:
                raise ValueError("undefined logit cosine")
            cosine += (x @ y) / norm
            # Stable ordering implements the same lower-ID tie break as greedy.
            left = np.argsort(-x, kind="stable")[:5]
            right = np.argsort(-y, kind="stable")[:5]
            if left[0] == right[0]:
                matches += 1
            elif first is None:
                first = start + j + 1
            overlap += len(set(left) & set(right)) / 5
    return {
        "baseline": base,
        "candidate": mode,
        "targets": n,
        "cosine": float(cosine / n),
        "top1": matches / n,
        "top5_overlap": overlap / n,
        "first_different_target_index": first,
        "mean_nll_baseline": loss_a / n,
        "mean_nll_candidate": loss_b / n,
        "ppl_baseline": math.exp(loss_a / n),
        "ppl_candidate": math.exp(loss_b / n),
        "relative_ppl_change": math.expm1((loss_b - loss_a) / n),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.reference, args.candidate), allow_nan=False))
