"""Compare two 52-layer trace fixtures using tools.score and per-point errors."""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from .score import SHARD_ROWS, score

BLOCK_POINT_RE = re.compile(r"^blk\.(\d+)\.(.+)$")
REQUIRED_META = ("ids", "source", "mode", "revision")


def _text(arr, name):
    if arr.ndim != 0:
        raise ValueError(f"{name} must be scalar")
    value = arr.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be text")
    if not value.strip():
        raise ValueError(f"missing {name}")
    return value


def _point_sort_key(name):
    match = BLOCK_POINT_RE.match(name)
    if match:
        return (0, int(match.group(1)), match.group(2))
    return (1, 0, name)


def _check_numeric(arr, name):
    if arr.dtype.kind not in "fiu" or arr.size == 0:
        raise ValueError(f"invalid numeric array for {name}")
    if arr.dtype.kind == "f" and not np.isfinite(arr).all():
        raise ValueError(f"non-finite values in {name}")


def _metrics(ref, cand, name):
    _check_numeric(ref, name)
    _check_numeric(cand, name)
    x = ref.astype(np.float64).ravel()
    y = cand.astype(np.float64).ravel()
    diff = y - x
    norm_x = float(np.linalg.norm(x))
    norm_y = float(np.linalg.norm(y))
    if norm_x == 0.0 or norm_y == 0.0:
        return {
            "rel_l2": None if not norm_x else 1.0,
            "cosine": None,
            "max_abs": float(np.max(np.abs(diff))),
        }
    rel_l2 = float(np.linalg.norm(diff) / norm_x)
    cosine = float(np.dot(x, y) / (norm_x * norm_y))
    max_abs = float(np.max(np.abs(diff)))
    if not (math.isfinite(rel_l2) and math.isfinite(cosine) and math.isfinite(max_abs)):
        raise ValueError(f"non-finite metrics for {name}")
    return {"rel_l2": rel_l2, "cosine": cosine, "max_abs": max_abs}


def _match_array(name, left, right, require_exact):
    if left.shape != right.shape:
        raise ValueError(f"shape mismatch for {name}")
    if require_exact and (
        left.dtype != right.dtype or left.tobytes() != right.tobytes()
    ):
        raise ValueError(f"byte mismatch for {name}")


def _compare_logits(reference, candidate, ids, require_exact):
    expected_shards = {
        f"head-{start // SHARD_ROWS}.npz" for start in range(0, len(ids), SHARD_ROWS)
    }
    for folder in (reference, candidate):
        actual = {p.name for p in folder.glob("head-*.npz")}
        if actual != expected_shards:
            raise ValueError("unexpected or missing logit shards")

    norm_ref = 0.0
    norm_cand = 0.0
    norm_diff = 0.0
    dot = 0.0
    max_abs = 0.0
    for start in range(0, len(ids), SHARD_ROWS):
        shard_name = f"head-{start // SHARD_ROWS}.npz"
        with (
            np.load(reference / shard_name) as rf,
            np.load(candidate / shard_name) as cf,
        ):
            if set(rf.files) != set(cf.files):
                raise ValueError(f"mismatched keys in {shard_name}")
            for key in rf.files:
                _match_array(f"{shard_name}:{key}", rf[key], cf[key], require_exact)
            ref_logits = rf["logits"]
            cand_logits = cf["logits"]
            _check_numeric(ref_logits, f"{shard_name}:logits")
            _check_numeric(cand_logits, f"{shard_name}:logits")
            x = ref_logits.astype(np.float64)
            y = cand_logits.astype(np.float64)
            diff = y - x
            norm_ref = math.hypot(norm_ref, float(np.linalg.norm(x)))
            norm_cand = math.hypot(norm_cand, float(np.linalg.norm(y)))
            norm_diff = math.hypot(norm_diff, float(np.linalg.norm(diff)))
            dot += float(np.sum(x * y))
            max_abs = max(max_abs, float(np.max(np.abs(diff))))

    if norm_ref == 0.0 or norm_cand == 0.0:
        raise ValueError("undefined cosine for logits")
    rel_l2 = norm_diff / norm_ref
    cosine = dot / (norm_ref * norm_cand)
    if not (math.isfinite(rel_l2) and math.isfinite(cosine) and math.isfinite(max_abs)):
        raise ValueError("non-finite metrics for logits")
    return {
        "rel_l2": rel_l2,
        "cosine": cosine,
        "max_abs": max_abs,
        "last_top1": [int(x[-1].argmax()), int(y[-1].argmax())],
    }


def compare(reference, candidate, *, require_exact=False):
    reference = Path(reference)
    candidate = Path(candidate)
    with (
        np.load(reference / "blocks.npz") as rf,
        np.load(candidate / "blocks.npz") as cf,
    ):
        ref_keys = set(rf.files)
        if ref_keys != set(cf.files):
            raise ValueError("mismatched blocks.npz keys")
        for key in REQUIRED_META:
            if key not in ref_keys:
                raise ValueError(f"missing {key} in blocks.npz")
        for key in ref_keys:
            _match_array(key, rf[key], cf[key], require_exact and key != "mode")

        source = _text(rf["source"], "source")
        if _text(cf["source"], "source") != source:
            raise ValueError("different source")
        revision = _text(rf["revision"], "revision")
        if _text(cf["revision"], "revision") != revision:
            raise ValueError("different revision")
        _text(rf["mode"], "mode")
        _text(cf["mode"], "mode")

        ids = rf["ids"]
        other_ids = cf["ids"]
        if ids.ndim != 1 or len(ids) < 2 or ids.dtype.kind not in "iu":
            raise ValueError("expected at least two valid IDs")
        if not np.array_equal(ids, other_ids):
            raise ValueError("different token sequences")

        point_keys = sorted(
            (k for k in ref_keys if k == "final_norm" or BLOCK_POINT_RE.match(k)),
            key=_point_sort_key,
        )
        if not point_keys:
            raise ValueError("missing trace points")
        for key in ref_keys:
            if key not in REQUIRED_META and key not in point_keys:
                if rf[key].dtype.kind == "f" and not np.isfinite(rf[key]).all():
                    raise ValueError(f"non-finite values in {key}")
                if cf[key].dtype.kind == "f" and not np.isfinite(cf[key]).all():
                    raise ValueError(f"non-finite values in {key}")
        points = {key: _metrics(rf[key], cf[key], key) for key in point_keys}

    result = score(reference, candidate)
    logits = _compare_logits(reference, candidate, ids, require_exact)
    result["revision"] = revision
    result["points"] = points
    result["logits"] = logits
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--require-exact",
        action="store_true",
        help="require byte-identical arrays except for mode labels",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            compare(args.reference, args.candidate, require_exact=args.require_exact),
            allow_nan=False,
        )
    )
