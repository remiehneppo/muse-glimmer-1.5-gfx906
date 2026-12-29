"""Evaluate layer fallback on independent 512-token dense replay chunks."""

import argparse
import json
import math
from pathlib import Path

LAYERS = range(3, 52, 4)


def parse(lines):
    points = {}
    positions = set()
    for line in lines:
        if not line.startswith("sparse_audit "):
            continue
        _, pos, layer, rows, k, err, mass = line.split()
        positions.add(int(pos))
        key = int(rows), int(k), int(layer)
        err, mass = float(err), float(mass)
        if key in points or not math.isfinite(err) or err < 0 or not 0 < mass <= 1:
            raise ValueError(f"invalid audit sample {line}")
        points[key] = {"rel_l2": err, "mass": mass}
    expected = {(r, k, i) for r in (1, 2, 4) for k in (128, 192, 256) for i in LAYERS}
    if points.keys() != expected or len(positions) != 1:
        raise ValueError("expected one full chunk, 13 layers and 9 configurations")
    return positions.pop(), points


def calibrate(train, validation, limit):
    # Keep a layer sparse only above every unsafe training mass. Also
    # evaluate the frozen mask, which needs no score reads during serving.
    result = []
    for rows in (1, 2, 4):
        for k in (128, 192, 256):
            a = [train[rows, k, i] for i in LAYERS]
            b = [validation[rows, k, i] for i in LAYERS]
            threshold = max((p["mass"] for p in a if p["rel_l2"] > limit), default=0)
            mask = sum(1 << j for j, p in enumerate(a) if p["rel_l2"] > limit)
            dynamic = [
                i for i, p in zip(LAYERS, b, strict=True) if p["mass"] > threshold
            ]
            frozen = [i for i in LAYERS if not mask & (1 << (i // 4))]
            bad = {i for i, p in zip(LAYERS, b, strict=True) if p["rel_l2"] > limit}
            result.append(
                {
                    "rows": rows,
                    "k": k,
                    "threshold": threshold,
                    "dense_mask": hex(mask),
                    "dynamic_sparse": dynamic,
                    "dynamic_misses": sorted(bad.intersection(dynamic)),
                    "frozen_sparse": frozen,
                    "frozen_misses": sorted(bad.intersection(frozen)),
                    "train": a,
                    "validation": b,
                }
            )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("train", type=Path)
    ap.add_argument("validation", type=Path)
    ap.add_argument("--max-rel-l2", type=float, default=0.01)
    args = ap.parse_args()
    pos, a = parse(args.train.read_text().splitlines())
    other, b = parse(args.validation.read_text().splitlines())
    if pos != other or a == b or not 0 < args.max_rel_l2 < 1:
        ap.error("use distinct prompts at the same position and a limit in (0,1)")
    print(
        json.dumps(
            {
                "pos": pos,
                "layers": list(LAYERS),
                "limit": args.max_rel_l2,
                "results": calibrate(a, b, args.max_rel_l2),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
