"""Compare each pinned LoRA projection with GGML or PEFT on CPU."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from .adapters import EMBED, PINS, load
from .rows import HIDDEN, VOCAB


def audit(root, name, ggml, python):
    adapter = load(root, name)
    folder = root / name
    if name == "meepen":
        command = [
            python,
            Path(__file__).resolve().parents[1] / "tests/lora_peft.py",
            folder,
        ]
    else:
        command = [ggml, folder / next(iter(PINS[name]["files"]))]
    raw = subprocess.run(command, stdout=subprocess.PIPE, check=True).stdout
    reference = np.frombuffer(raw, "<f4").reshape(-1, HIDDEN)
    actual = []
    for module, (a, _) in adapter.pairs.items():
        if module == EMBED:
            x = np.array([0, VOCAB - 1, 7, 0])
        else:
            x = ((np.arange(a.shape[1]) * 37 % 251) - 125).astype("f4")[None] / 128
        actual.append(adapter.delta(module, x, 0.75))
    actual = np.concatenate(actual)
    if actual.shape != reference.shape or not np.isfinite(reference).all():
        raise ValueError("invalid oracle output")
    diff = actual.astype("f8") - reference
    rel = np.linalg.norm(diff, axis=1) / np.maximum(
        np.linalg.norm(reference.astype("f8"), axis=1), 1e-30
    )
    if np.max(rel) >= 1e-4:
        raise ValueError(f"{name} row {rel.argmax()} relative error {rel.max()}")
    return {
        "adapter": name,
        "revision": PINS[name]["revision"],
        "rank": adapter.rank,
        "alpha": adapter.alpha,
        "strength": 0.75,
        "modules": len(adapter.pairs),
        "rows": len(actual),
        "max_abs": float(np.max(np.abs(diff))),
        "max_row_rel_l2": float(rel.max()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--ggml", type=Path, required=True)
    parser.add_argument("--peft-python", type=Path, required=True)
    args = parser.parse_args()
    rows = [audit(args.root, name, args.ggml, args.peft_python) for name in PINS]
    print(json.dumps(rows, allow_nan=False, indent=2))
