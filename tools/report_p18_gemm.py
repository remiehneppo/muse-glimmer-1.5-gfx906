"""Check the P18 GEMM screening grid, fixed trace and cold-prompt measurements."""

import hashlib
import json
import math
import sys
from pathlib import Path


def validate_tiles(rows):
    shapes = {(39936, 6656), (6656, 19968)}
    kernels = {"engine_64x64", "two_blocks", "next_group"}
    expected = {
        (m, n, k, name)
        for m in (64, 128, 256, 512)
        for n, k in shapes
        for name in kernels
    }
    for row in rows:
        key = tuple(row[k] for k in ("m", "n", "k", "kernel"))
        if key not in expected or row["local"] or row["lds"] != 16384:
            raise ValueError(f"invalid or duplicate tile {key}")
        if not 0 < row["p50_us"] <= row["p95_us"] < math.inf:
            raise ValueError(f"invalid timing for {key}")
        expected.remove(key)
    if expected:
        raise ValueError(f"missing tiles {expected}")


def trace_hashes(root, tokens=128):
    result = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.iterdir())
        if p.is_file()
    }
    meta = json.loads((root / "meta.json").read_text())
    expected = {f"{key}.bin" for key in meta["keys"]}
    expected.update({"logits.bin", "meta.json", "final_norm.bin"})
    if meta["m"] != tokens or len(expected) != 51 or expected != result.keys():
        raise ValueError(f"incomplete trace in {root}")
    return result


def report(root):
    tiles = [
        json.loads(line) for line in (root / "micro3.jsonl").read_text().splitlines()
    ]
    validate_tiles(tiles)
    base, new = (
        json.loads((root / f"{name}.json").read_text()) for name in ("base", "new")
    )
    if (
        base["command"][1:] != new["command"][1:]
        or base["prompt_sha256"] != new["prompt_sha256"]
    ):
        raise ValueError("workloads differ")
    changes = {}
    for length, a, b in zip(
        (2048, 8192, 32768), base["rows"], new["rows"], strict=True
    ):
        if (
            a["ids_sha"] != b["ids_sha"]
            or a["prompt_sha256"] != b["prompt_sha256"]
            or any(
                r["prefill_tokens_run"] != length
                or r["prompt_tokens"] != length
                or r["generated_tokens"] != 17
                or r["phase"] != "cold"
                for r in (a, b)
            )
        ):
            raise ValueError(f"invalid prefill or greedy mismatch at {length}")
        changes[length] = round(100 * (b["ttft_ms"] / a["ttft_ms"] - 1), 3)
    hashes = trace_hashes(root / "base-trace")
    if hashes != trace_hashes(root / "candidate/muse-run-trace"):
        raise ValueError("fixed trace differs")
    return {
        "ttft_change_pct": changes,
        "trace_sha256": hashes,
        "tiles": tiles,
        "base": base,
        "candidate": new,
    }


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=1))
