"""Compare GPU DFlashDrafter trace dump against CPU BF16 reference (tools.dflash_ref)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .dflash_ref import DFlash2Reference, bf16_u16_to_f32, NUM_LAYERS, HIDDEN_SIZE


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a.astype(np.float64)))
    nb = float(np.linalg.norm(b.astype(np.float64)))
    diff = float(np.linalg.norm((a - b).astype(np.float64)))
    return diff / max(na, nb, 1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument("--assistant-dir", type=Path, default=Path(".local/assistant"))
    parser.add_argument("--target-dir", type=Path, default=Path(".local/target"))
    args = parser.parse_args()

    kv = {}
    for line in (args.trace_dir / "meta.txt").read_text(encoding="utf-8").splitlines():
        k, v = line.split("=", 1)
        kv[k] = v
    prompt_len = int(kv["prompt_len"])
    anchor = int(kv["anchor"])
    block_size = int(kv["block_size"])
    gpu_drafts = [int(x) for x in kv["drafts"].split(",") if x]

    taps_u16 = np.fromfile(args.trace_dir / "taps_bf16.bin", dtype=np.uint16).reshape(
        prompt_len, 5 * HIDDEN_SIZE
    )
    taps_f32 = bf16_u16_to_f32(taps_u16)

    ref = DFlash2Reference(args.assistant_dir, args.target_dir)
    try:
        ref.commit_context(taps_f32)
        cpu_trace: dict[str, np.ndarray] = {}
        cpu_drafts = ref.draft_block(anchor, block_size=block_size, trace_out=cpu_trace)
    finally:
        ref.close()

    checks = [
        ("embed", (block_size, HIDDEN_SIZE), 1e-4),
        *((f"layer_{i}", (block_size, HIDDEN_SIZE), 2e-2) for i in range(NUM_LAYERS)),
        ("final_norm", (block_size, HIDDEN_SIZE), 2e-2),
        ("logits", (block_size - 1, 202048), 5e-3),
    ]
    max_err = 0.0
    for name, shape, tol in checks:
        gpu_arr = np.fromfile(args.trace_dir / f"{name}.bin", dtype=np.float32).reshape(shape)
        err = rel_l2(gpu_arr, cpu_trace[name])
        max_err = max(max_err, err)
        print(f"  {name:12s} rel_l2={err:.6e} (limit={tol:.0e})")
        if err >= tol:
            raise AssertionError(f"{name} rel_l2={err} >= {tol}")

    print(f"  gpu_drafts={gpu_drafts}")
    print(f"  cpu_drafts={cpu_drafts}")
    if gpu_drafts != cpu_drafts:
        raise AssertionError(f"drafts mismatch: gpu={gpu_drafts} cpu={cpu_drafts}")
    print(f"TRACE PARITY PASS (block_size={block_size}, max_rel_l2={max_err:.6e}, drafts exact)")


if __name__ == "__main__":
    main()
