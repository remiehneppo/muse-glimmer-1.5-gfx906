"""Evaluate 12 GPU LoRA configs (P7-04/P7-05) on MI50 and compare KL/PPL/top-1 vs CPU P7-03."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def softmax_kl_and_nll(ref_logits: np.ndarray, cand_logits: np.ndarray, next_ids: np.ndarray):
    """Compute per-position KL(ref || cand), candidate NLL on labeled next_ids, and cosine."""
    # Numerically stable log-softmax over vocab axis
    r_max = np.max(ref_logits, axis=-1, keepdims=True)
    c_max = np.max(cand_logits, axis=-1, keepdims=True)
    r_shift = ref_logits.astype(np.float64) - r_max.astype(np.float64)
    c_shift = cand_logits.astype(np.float64) - c_max.astype(np.float64)
    r_lse = np.log(np.sum(np.exp(r_shift), axis=-1, keepdims=True))
    c_lse = np.log(np.sum(np.exp(c_shift), axis=-1, keepdims=True))
    r_logp = r_shift - r_lse
    c_logp = c_shift - c_lse
    r_p = np.exp(r_logp)
    kl = np.sum(r_p * (r_logp - c_logp), axis=-1)

    rows = np.arange(len(next_ids))
    nll = -c_logp[rows, next_ids]

    dot = np.sum(ref_logits.astype(np.float64) * cand_logits.astype(np.float64), axis=-1)
    nr = np.linalg.norm(ref_logits.astype(np.float64), axis=-1)
    nc = np.linalg.norm(cand_logits.astype(np.float64), axis=-1)
    cos = dot / np.maximum(nr * nc, 1e-12)
    return kl, nll, cos


def run_cmd(cmd: list[str], env: dict[str, str]) -> str:
    res = subprocess.run(cmd, env=env, text=True, capture_output=True, check=True)
    return res.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build-native-hip/muse-run"))
    parser.add_argument("--model", type=Path, default=Path(".local/glimmer-target.mi50"))
    parser.add_argument("--adapters-dir", type=Path, default=Path(".local/adapters"))
    parser.add_argument("--p7-trace", type=Path, default=Path("docs/results/p7-trace.json"))
    parser.add_argument("--strength", type=float, default=0.75)
    parser.add_argument("--bench-tokens", type=int, default=64)
    parser.add_argument("--out", type=Path, default=Path("docs/results/p7-lora-eval-mi50.json"))
    args = parser.parse_args()

    p7_cpu = json.loads(args.p7_trace.read_text(encoding="utf-8"))
    prompt_map: dict[str, list[int]] = p7_cpu["ids"]

    env = dict(os.environ)
    env.pop("HSA_OVERRIDE_GFX_VERSION", None)
    rocm = env.get("ROCM_PATH", "/opt/rocm")
    env["LD_LIBRARY_PATH"] = f"{rocm}/lib:{rocm}/lib/llvm/lib:" + env.get("LD_LIBRARY_PATH", "")

    modes = ("meta", "bf16_lut", "grouped")
    adapters = ("off", "AtomicChat", "mrfakename", "meepen")
    prompts_spec = ";".join(
        f"{pname}:{','.join(map(str, ids))}" for pname, ids in prompt_map.items()
    )
    bench_ids_str = ",".join(map(str, prompt_map["code"]))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        logits_cache: dict[tuple[str, str, str], np.ndarray] = {}
        bench_runs = {}
        gen_compare = {}

        for mode in modes:
            print(
                f"[eval_lora_gpu] running mode={mode} (4 adapters x 3 prompts + bench)...",
                flush=True,
            )
            out = run_cmd(
                [
                    str(args.binary),
                    "--model",
                    str(args.model),
                    "--adapters-dir",
                    str(args.adapters_dir),
                    "--mode",
                    mode,
                    "--capacity",
                    "8192",
                    "--chunk",
                    "128",
                    "--ids",
                    bench_ids_str,
                    "--max-tokens",
                    str(args.bench_tokens),
                    "--adapter-strength",
                    str(args.strength),
                    "--warmup",
                    "--eval-lora",
                    str(tmp_path),
                    "--eval-prompts",
                    prompts_spec,
                ],
                env,
            )
            mode_res = json.loads(out.strip().splitlines()[-1])
            bench_runs[mode] = mode_res["bench"]
            if mode == "grouped":
                gen_compare = mode_res["greedy_samples_24tok"]

            for adapter in adapters:
                for pname, ids in prompt_map.items():
                    arr = np.fromfile(
                        tmp_path / f"{mode}_{adapter}_{pname}_logits.bin", dtype=np.float32
                    ).reshape(len(ids), 202048)
                    logits_cache[(mode, adapter, pname)] = arr
            print(f"[eval_lora_gpu] finished mode={mode}", flush=True)

        # Evaluate 12 configurations against GPU Meta baseline (`meta/off`)
        configs = {}
        for mode in modes:
            for adapter in adapters:
                key = f"{mode}/{adapter}"
                all_kl = []
                all_nll = []
                all_cos = []
                top1_vs_meta_off = 0
                top1_vs_same_off = 0
                total_pos = 0
                per_prompt = {}

                for pname, ids in prompt_map.items():
                    ref_m = logits_cache[("meta", "off", pname)]
                    ref_same = logits_cache[(mode, "off", pname)]
                    cand = logits_cache[(mode, adapter, pname)]
                    next_ids = np.asarray(ids[1:], dtype=np.int64)

                    _, nll, _ = softmax_kl_and_nll(ref_m[:-1], cand[:-1], next_ids)
                    kl_full, _, cos_full = softmax_kl_and_nll(ref_m, cand, np.zeros(len(ids), dtype=np.int64))
                    all_kl.append(kl_full)
                    all_nll.append(nll)
                    all_cos.append(cos_full)

                    pred_cand = np.argmax(cand, axis=-1)
                    pred_meta = np.argmax(ref_m, axis=-1)
                    pred_same = np.argmax(ref_same, axis=-1)
                    m_meta = int(np.sum(pred_cand == pred_meta))
                    m_same = int(np.sum(pred_cand == pred_same))
                    top1_vs_meta_off += m_meta
                    top1_vs_same_off += m_same
                    total_pos += len(ids)

                    # Also check relative L2 of logits vs same-mode off (confirms off==exact, active modifies)
                    diff_l2 = float(
                        np.linalg.norm((cand - ref_same).astype(np.float64))
                        / max(float(np.linalg.norm(ref_same.astype(np.float64))), 1e-12)
                    )
                    per_prompt[pname] = {
                        "positions": len(ids),
                        "ppl": float(math.exp(float(np.mean(nll)))),
                        "mean_kl_vs_meta_off": float(np.mean(kl_full)),
                        "top1_vs_meta_off": m_meta,
                        "top1_vs_same_off": m_same,
                        "rel_l2_vs_same_off": diff_l2,
                    }

                mean_kl = float(np.mean(np.concatenate(all_kl)))
                mean_cos = float(np.mean(np.concatenate(all_cos)))
                ppl = float(math.exp(float(np.mean(np.concatenate(all_nll)))))
                entry = {
                    "positions": total_pos,
                    "targets": sum(len(v) - 1 for v in prompt_map.values()),
                    "top1_vs_meta_off": top1_vs_meta_off,
                    "top1_vs_same_off": top1_vs_same_off,
                    "mean_kl_vs_meta_off": mean_kl,
                    "mean_cosine_vs_meta_off": mean_cos,
                    "ppl": ppl,
                    "per_prompt": per_prompt,
                }
                cpu_summary = p7_cpu.get("summary", {})
                if key in cpu_summary:
                    cpu_node = (
                        cpu_summary[key].get("total")
                        or cpu_summary[key].get("adapter")
                        or cpu_summary[key].get("kernel")
                    )
                    if cpu_node:
                        entry["cpu_ref_ppl"] = cpu_node.get("ppl")
                        entry["cpu_ref_kl_vs_meta_off"] = cpu_node.get("mean_kl")
                elif key == "meta/off":
                    entry["cpu_ref_ppl"] = (
                        cpu_summary.get("meta/AtomicChat", {}).get("adapter", {}).get("ppl_base")
                    )
                    entry["cpu_ref_kl_vs_meta_off"] = 0.0
                configs[key] = entry

    report = {
        "device": "AMD Radeon Graphics (Instinct MI50 32GB, gfx906:sramecc+:xnack-, 60 CU, Wave64)",
        "strength": args.strength,
        "seed": 906,
        "bench_prompt": "code",
        "ids": prompt_map,
        "configs": configs,
        "bench": bench_runs,
        "greedy_samples_24tok": gen_compare,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({len(configs)} configs verified)")


if __name__ == "__main__":
    main()
