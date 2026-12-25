"""Compare pinned 52-block LoRA runs without sampling or changing the prompt."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .adapter_trace import TASKS, verify_original
from .adapters import PINS, load
from .checkpoint import PIN, REVISION
from .quant import activation
from .reference import BASE, TRACE
from .replay import exact
from .rows import FFN, HIDDEN, Q_ROWS, VOCAB
from .score import SHARD_ROWS, metadata, shard

MODES = ("meta", "grouped", "bf16_lut")
TAGS = ("off", *PINS)


def logit_metrics(reference, candidate, ids):
    """Score every distribution, but only rows with a known next ID for NLL."""
    a, b, ids = map(np.asarray, (reference, candidate, ids))
    if (
        a.ndim != 2
        or b.shape != a.shape
        or len(a) < 2
        or a.shape[1] < 5
        or ids.shape != (len(a),)
        or ids.dtype.kind not in "iu"
        or ids.min() < 0
        or ids.max() >= a.shape[1]
        or any(x.dtype.kind != "f" or not np.isfinite(x).all() for x in (a, b))
    ):
        raise ValueError("invalid logits or token IDs")
    kl = cosine = base = loss = 0.0
    matches = 0
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        x, y = x.astype("f8"), y.astype("f8")
        denom = np.linalg.norm(x) * np.linalg.norm(y)
        if not denom:
            raise ValueError("undefined cosine")
        cosine += np.clip((x @ y) / denom, -1, 1)
        final_match = bool(x.argmax() == y.argmax())
        matches += final_match
        x -= x.max()
        y -= y.max()
        p = np.exp(x)
        norm = p.sum()
        x -= math.log(norm)
        y -= math.log(np.exp(y).sum())
        kl += max(0.0, float(p @ (x - y)) / norm)
        if i + 1 < len(ids):
            base -= x[ids[i + 1]]
            loss -= y[ids[i + 1]]
    return {
        "kl": kl / len(ids),
        "cosine": float(cosine / len(ids)),
        "matches": matches,
        "final_match": final_match,
        "nll_base": float(base / (len(ids) - 1)),
        "nll": float(loss / (len(ids) - 1)),
    }


def validate_run(folder, mode):
    info = json.loads((folder / "run.json").read_text())
    strength = info["strength"]
    if (
        info["revision"] != REVISION
        or info["pins"] != PINS
        or info["controls"] != (["zero", "off"] if mode == "meta" else ["off"])
        or type(strength) not in (int, float)
        or not math.isfinite(strength)
        or not strength
    ):
        raise ValueError("invalid run metadata")
    return strength


def check_activation(arrays, layer):
    for projection, source in (("o_proj", "gated"), ("down_proj", "swiglu")):
        key = f"blk.{layer}.{projection}"
        codes, scale = activation(arrays[f"blk.{layer}.{source}"])
        exact(key + ".a8", arrays[key + ".a8"], codes)
        exact(key + ".sx", arrays[key + ".sx"], scale)


def read_trace(folder, mode, tag):
    ids, meta = metadata(folder)
    label = mode if tag == "off" else mode + "+" + tag
    origin = json.loads(meta["source"])
    if (
        meta["mode"] != label + "-a8-swaBF16-globalQ4"
        or origin["revision"] != REVISION
        or origin["sha256"] != {k: v["sha256"] for k, v in PIN["files"].items()}
    ):
        raise ValueError(f"unexpected source or mode in {folder}")
    n = len(ids)
    shapes = {"final_norm": (n, HIDDEN)}
    for i in TRACE:
        prefix = f"blk.{i}."
        for k, shape in {
            "q": (n, 32, 128),
            "k": (n, 2, 128),
            "v": (n, 2, 128),
            "gated": (n, Q_ROWS),
            "residual": (n, HIDDEN),
            "swiglu": (n, FFN),
            "ffn": (n, HIDDEN),
            "x": (n, HIDDEN),
        }.items():
            shapes[prefix + k] = shape
        for name, width in (("o_proj", Q_ROWS), ("down_proj", FFN)):
            shapes[prefix + name + ".a8"] = (n, width)
            shapes[prefix + name + ".sx"] = (n, 1)
    with np.load(folder / "blocks.npz") as data:
        if data["revision"].item() != REVISION or set(data.files) != set(shapes) | {
            "ids",
            "mode",
            "revision",
            "source",
        }:
            raise ValueError("unexpected trace keys")
        arrays = {k: data[k] for k in shapes}
    for key, shape in shapes.items():
        dtype = "i1" if key.endswith(".a8") else "f2" if key.endswith(".sx") else "f4"
        x = arrays[key]
        if x.shape != shape or x.dtype != np.dtype(dtype) or not np.isfinite(x).all():
            raise ValueError(f"bad trace array {key}")
        if (dtype == "i1" and (x == -128).any()) or (dtype == "f2" and (x <= 0).any()):
            raise ValueError(f"invalid A8 trace {key}")
    for layer in TRACE:
        check_activation(arrays, layer)
    expected_shards = {f"head-{i // SHARD_ROWS}.npz" for i in range(0, n, SHARD_ROWS)}
    if {p.name for p in folder.glob("head-*.npz")} != expected_shards:
        raise ValueError("missing or extra logit shards")
    logits = np.empty((n, VOCAB), "f4")
    for start in range(0, n, SHARD_ROWS):
        shard(folder, start, ids)
        with np.load(folder / f"head-{start // SHARD_ROWS}.npz") as f:
            if f["logits"].dtype != logits.dtype:
                raise ValueError("expected float32 logits")
            logits[start : start + SHARD_ROWS] = f["logits"]
    return ids, arrays, logits


def compare(left, right, require_exact=False):
    ids, a, x = left
    other, b, y = right
    exact("ids", ids, other)
    if require_exact:
        exact("logits", x, y)
        for key in a:
            exact(key, a[key], b[key])
    counts = {}
    errors = {}
    absolute = {}
    for key, ref in a.items():
        if key.endswith((".a8", ".sx")):
            kind = key.split(".", 2)[-1]
            counts[kind] = counts.get(kind, 0) + int(np.count_nonzero(ref != b[key]))
        else:
            r = ref.astype("f8")
            diff = np.linalg.norm(b[key] - r)
            norm = np.linalg.norm(r)
            errors[key] = float(diff / norm) if norm else None
            if not norm:
                absolute[key] = float(diff)
    return {
        "tokens": len(ids),
        **logit_metrics(x, y, ids),
        "changed": counts,
        "rel_l2": errors,
        "zero_ref_abs_l2": absolute,
        "last_top1": [int(x[-1].argmax()), int(y[-1].argmax())],
    }


def aggregate(rows):
    n = sum(r["tokens"] for r in rows)
    targets = n - len(rows)

    def ppl(key):
        return math.exp(sum((r["tokens"] - 1) * r[key] for r in rows) / targets)

    return {
        "positions": n,
        "mean_cosine": sum(r["tokens"] * r["cosine"] for r in rows) / n,
        "targets": targets,
        "matches": sum(r["matches"] for r in rows),
        "final_matches": sum(r["final_match"] for r in rows),
        "mean_kl": sum(r["tokens"] * r["kl"] for r in rows) / n,
        "ppl_base": ppl("nll_base"),
        "ppl": ppl("nll"),
        "changed": {
            key: sum(r["changed"][key] for r in rows) for key in rows[0]["changed"]
        },
    }


def delta_sensitivity(arrays, adapter, strength):
    """Isolate A8 rounding on just the LoRA term; never feed it into the graph."""
    result = {}
    for op, block, source in (
        ("o_proj", "self_attn", "gated"),
        ("down_proj", "mlp", "swiglu"),
    ):
        ref_sq = error_sq = 0.0
        for layer in TRACE:
            key = f"blk.{layer}."
            name = f"{BASE}layers.{layer}.{block}.{op}"
            x = arrays[key + source]
            rounded = arrays[key + op + ".a8"] * arrays[key + op + ".sx"].astype("f4")
            ref = adapter.delta(name, x, strength).astype("f8")
            diff = adapter.delta(name, rounded, strength) - ref
            ref_sq += float(np.sum(ref * ref))
            error_sq += float(np.sum(diff * diff))
        result[op] = math.sqrt(error_sq / ref_sq) if ref_sq else None
    return result


def report(roots, fixtures, adapters):
    results = {}
    inputs = {}
    strength = None
    sensitivity = {tag: {} for tag in PINS}
    weights = {tag: load(adapters, tag) for tag in PINS}
    for task in TASKS:
        paths = {mode: root / task for mode, root in zip(MODES, roots, strict=True)}
        for mode, folder in paths.items():
            current = validate_run(folder, mode)
            if strength is not None and strength != current:
                raise ValueError("mixed adapter strengths")
            strength = current
        off = {
            mode: read_trace(folder / "off", mode, "off")
            for mode, folder in paths.items()
        }
        for mode, trace in off.items():
            source_mode = "grouped" if mode == "grouped" else "meta"
            verify_original(fixtures / task / source_mode, *trace)
        inputs[task] = off["meta"][0].tolist()
        for tag in TAGS:
            baseline = (
                off["meta"]
                if tag == "off"
                else read_trace(paths["meta"] / tag, "meta", tag)
            )
            if tag != "off":
                sensitivity[tag][task] = delta_sensitivity(
                    baseline[1], weights[tag], strength
                )
            for mode, folder in paths.items():
                if tag == "off":
                    trace = off[mode]
                elif mode == "meta":
                    trace = baseline
                else:
                    trace = read_trace(folder / tag, mode, tag)
                row = {}
                if tag != "off":
                    row["adapter"] = compare(off[mode], trace)
                if mode != "meta":
                    row["kernel"] = compare(baseline, trace, mode == "bf16_lut")
                if mode == "grouped" and tag != "off":
                    row["total"] = compare(off["meta"], trace)
                if row:
                    results.setdefault(f"{mode}/{tag}", {})[task] = row
    summary = {
        name: {
            axis: aggregate([task[axis] for task in tasks.values()])
            for axis in tasks["vi"]
        }
        for name, tasks in results.items()
    }
    return {
        "backend": "cpu",
        "ids": inputs,
        "verified": {
            "off_against_fixture": list(MODES),
            "zero_during_capture": ["meta"],
            "bf16_lut_exact": list(TAGS),
        },
        "revision": REVISION,
        "strength": strength,
        "adapters": {k: v["revision"] for k, v in PINS.items()},
        "summary": summary,
        "a8_delta_sensitivity": sensitivity,
        "tasks": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for mode in MODES:
        parser.add_argument(mode, type=Path)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--adapters", type=Path, required=True)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    data = report([getattr(args, m) for m in MODES], args.fixtures, args.adapters)
    if args.summary_only:
        del data["tasks"]
    print(json.dumps(data, allow_nan=False, indent=2))
