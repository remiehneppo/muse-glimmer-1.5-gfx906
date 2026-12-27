"""P9-04 attention quality gate: distribution drift (KL/PPL/top-k) and needle recall.

Compares default fixed-schedule attention against --adaptive-split-k (or an
alternate candidate binary/flags) using real prefill KV cache.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

VOCAB_SIZE = 202048

# Independent holdout token-ID suite distinct from Round 2/P7 prompts.
# Each prompt has at least 96 tokens so prefix_len=32 yields >= 64 decode steps.
def _make_holdout_suite() -> dict[str, dict[str, Any]]:
    def seq(seed_ids: list[int], length: int, stride: int) -> list[int]:
        out = [200000] + list(seed_ids)
        idx = 0
        while len(out) < length:
            out.append(250 + ((idx * stride + 17) % 12000))
            idx += 1
        return out[:length]

    return {
        "vi_holdout": {
            "prefix_len": 32,
            "ids": seq(
                [45404, 2830, 12077, 7399, 2469, 25794, 30309, 26, 4376, 4029, 6365, 8727],
                96,
                37,
            ),
        },
        "en_holdout": {
            "prefix_len": 32,
            "ids": seq(
                [40, 104, 324, 10733, 159276, 1556, 198, 460, 695, 1327, 508, 1153],
                96,
                53,
            ),
        },
        "py_holdout": {
            "prefix_len": 32,
            "ids": seq(
                [1251, 5357, 2595, 1960, 277, 677, 831, 3721, 220, 30, 368, 3081],
                96,
                71,
            ),
        },
    }


def compute_distribution_metrics(
    ref_logits: np.ndarray,
    cand_logits: np.ndarray,
    next_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute KL(ref || cand), cosine similarity, top-1/top-5 match, and PPL."""
    if ref_logits.shape != cand_logits.shape or ref_logits.ndim != 2:
        raise ValueError(f"logit shape mismatch: {ref_logits.shape} vs {cand_logits.shape}")
    steps = ref_logits.shape[0]
    r64 = ref_logits.astype(np.float64)
    c64 = cand_logits.astype(np.float64)

    r_shift = r64 - np.max(r64, axis=-1, keepdims=True)
    c_shift = c64 - np.max(c64, axis=-1, keepdims=True)
    r_logp = r_shift - np.log(np.sum(np.exp(r_shift), axis=-1, keepdims=True))
    c_logp = c_shift - np.log(np.sum(np.exp(c_shift), axis=-1, keepdims=True))
    r_p = np.exp(r_logp)
    kl = np.sum(r_p * (r_logp - c_logp), axis=-1)

    dots = np.sum(r64 * c64, axis=-1)
    norms = np.maximum(np.linalg.norm(r64, axis=-1) * np.linalg.norm(c64, axis=-1), 1e-12)
    cos = dots / norms

    ref_top1 = np.argmax(ref_logits, axis=-1)
    cand_top1 = np.argmax(cand_logits, axis=-1)
    top1_matches = int(np.sum(ref_top1 == cand_top1))

    top5_ref = np.argpartition(ref_logits, -5, axis=-1)[:, -5:]
    top5_matches = sum(int(cand_top1[i] in top5_ref[i]) for i in range(steps))

    out: dict[str, Any] = {
        "steps": steps,
        "mean_kl": float(np.mean(kl)),
        "max_kl": float(np.max(kl)),
        "mean_cosine": float(np.mean(cos)),
        "min_cosine": float(np.min(cos)),
        "top1_matches": top1_matches,
        "top1_match_rate": float(top1_matches / steps) if steps else 1.0,
        "top5_matches": top5_matches,
        "top5_match_rate": float(top5_matches / steps) if steps else 1.0,
    }
    if next_ids is not None:
        if len(next_ids) != steps:
            raise ValueError(f"next_ids length mismatch: {len(next_ids)} vs {steps}")
        rows = np.arange(steps)
        ref_nll = -r_logp[rows, next_ids]
        cand_nll = -c_logp[rows, next_ids]
        ref_ppl = float(math.exp(float(np.mean(ref_nll))))
        cand_ppl = float(math.exp(float(np.mean(cand_nll))))
        ppl_delta_pct = ((cand_ppl - ref_ppl) / ref_ppl * 100.0) if ref_ppl > 0.0 else 0.0
        out["ref_ppl"] = ref_ppl
        out["cand_ppl"] = cand_ppl
        out["ppl_delta_pct"] = ppl_delta_pct
    return out


def first_divergence(ref_ids: list[int], cand_ids: list[int]) -> int | None:
    """Return 0-based index of the first differing ID, or None if identical."""
    for idx, (a, b) in enumerate(zip(ref_ids, cand_ids)):
        if a != b:
            return idx
    if len(ref_ids) != len(cand_ids):
        return min(len(ref_ids), len(cand_ids))
    return None


def build_needle_prompt(
    length: int,
    depth: float,
    needle_ids: list[int],
    query_ids: list[int],
    filler_base: int = 300,
    filler_period: int = 193,
) -> tuple[list[int], int]:
    """Construct a haystack prompt of exact `length` with needle inserted at `depth`."""
    if not (0.0 <= depth <= 1.0):
        raise ValueError("depth must be in [0.0, 1.0]")
    overhead = 1 + len(needle_ids) + len(query_ids)
    if length < overhead:
        raise ValueError(f"length {length} smaller than needle+query overhead {overhead}")
    filler_total = length - overhead
    insert_at = int(round(filler_total * depth))
    before = [filler_base + (i % filler_period) for i in range(insert_at)]
    after = [
        filler_base + ((insert_at + i) % filler_period)
        for i in range(filler_total - insert_at)
    ]
    prompt = [200000] + before + list(needle_ids) + after + list(query_ids)
    if len(prompt) != length:
        raise AssertionError("needle prompt length drift")
    return prompt, 1 + insert_at


def evaluate_verdict(
    dist_summary: dict[str, Any] | None,
    needle_summary: dict[str, Any] | None,
    max_mean_kl: float = 0.05,
    max_ppl_delta_pct: float = 2.0,
    min_needle_recall: float = 1.0,
) -> dict[str, Any]:
    """Produce a structured verdict: established, limited, or refuted."""
    checks: dict[str, bool] = {}
    reasons: list[str] = []

    if dist_summary is not None:
        kl_ok = dist_summary["mean_kl"] <= max_mean_kl
        checks["mean_kl_ok"] = kl_ok
        if not kl_ok:
            reasons.append(f"mean_kl={dist_summary['mean_kl']:.6f} > {max_mean_kl}")
        if "ppl_delta_pct" in dist_summary:
            ppl_ok = abs(dist_summary["ppl_delta_pct"]) <= max_ppl_delta_pct
            checks["ppl_delta_ok"] = ppl_ok
            if not ppl_ok:
                reasons.append(
                    f"ppl_delta_pct={dist_summary['ppl_delta_pct']:.3f}% exceeds +/-{max_ppl_delta_pct}%"
                )

    if needle_summary is not None:
        recall_ok = needle_summary["recall_rate"] >= min_needle_recall
        checks["needle_recall_ok"] = recall_ok
        if not recall_ok:
            reasons.append(
                f"needle_recall={needle_summary['recall_rate']:.3f} < {min_needle_recall}"
            )

    if not checks:
        verdict = "limited"
    elif all(checks.values()):
        verdict = "established" if (dist_summary is not None and needle_summary is not None) else "limited"
    else:
        verdict = "refuted"

    return {
        "verdict": verdict,
        "thresholds": {
            "max_mean_kl": max_mean_kl,
            "max_ppl_delta_pct": max_ppl_delta_pct,
            "min_needle_recall": min_needle_recall,
        },
        "checks": checks,
        "reasons": reasons,
    }


def _load_suite(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    if args.suite is not None:
        return json.loads(args.suite.read_text(encoding="utf-8"))
    return _make_holdout_suite()


def _write_prompts_file(path: Path, suite: dict[str, dict[str, Any]]) -> None:
    lines = []
    for name, spec in suite.items():
        ids = ",".join(str(int(x)) for x in spec["ids"])
        lines.append(f"{name}:{int(spec['prefix_len'])}:{ids}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_dist_eval(args: argparse.Namespace, suite: dict[str, dict[str, Any]]) -> dict[str, Any]:
    env = dict(os.environ)
    env.pop("HSA_OVERRIDE_GFX_VERSION", None)
    max_len = max(len(spec["ids"]) for spec in suite.values())
    capacity = max(args.capacity, max_len + args.gen_tokens + 64)

    with tempfile.TemporaryDirectory(prefix="muse_p904_dist_") as tmp:
        tmp_path = Path(tmp)
        prompts_file = tmp_path / "prompts.txt"
        _write_prompts_file(prompts_file, suite)
        ref_dir = tmp_path / "ref"
        cand_dir = tmp_path / "cand"

        def run_one(binary: Path, out_dir: Path, extra_args: list[str]) -> dict[str, Any]:
            cmd = [
                str(binary),
                "--model",
                str(args.model),
                "--kv-mode",
                args.kv_mode,
                "--capacity",
                str(capacity),
                "--chunk",
                str(args.chunk),
                "--max-tokens",
                str(args.gen_tokens),
                "--eval-decode-logits",
                str(out_dir),
                "--eval-prompts-file",
                str(prompts_file),
                *extra_args,
            ]
            res = subprocess.run(cmd, env=env, text=True, capture_output=True, check=True)
            return json.loads(res.stdout.strip().splitlines()[-1])

        ref_meta = run_one(args.ref_binary, ref_dir, args.ref_arg)
        cand_extra = list(args.cand_arg) if args.cand_arg else ["--adaptive-split-k"]
        cand_meta = run_one(args.cand_binary, cand_dir, cand_extra)

        ref_by_name = {p["name"]: p for p in ref_meta["prompts"]}
        cand_by_name = {p["name"]: p for p in cand_meta["prompts"]}

        per_prompt: dict[str, Any] = {}
        all_kl: list[float] = []
        all_top1 = 0
        all_top5 = 0
        all_steps = 0
        ref_nll_sum = 0.0
        cand_nll_sum = 0.0
        for name, spec in suite.items():
            rm = ref_by_name[name]
            cm = cand_by_name[name]
            steps = int(rm["decode_steps"])
            ref_logits = np.fromfile(ref_dir / rm["logits_file"], dtype=np.float32).reshape(
                steps, VOCAB_SIZE
            )
            cand_logits = np.fromfile(cand_dir / cm["logits_file"], dtype=np.float32).reshape(
                steps, VOCAB_SIZE
            )
            prefix_len = int(spec["prefix_len"])
            next_ids = np.asarray(spec["ids"][prefix_len + 1 : prefix_len + steps + 1], dtype=np.int64)
            target_ok = len(next_ids) == steps
            metrics = compute_distribution_metrics(
                ref_logits, cand_logits, next_ids if target_ok else None
            )
            metrics["first_greedy_divergence"] = first_divergence(
                rm["greedy_ids"], cm["greedy_ids"]
            )
            per_prompt[name] = metrics
            all_kl.append(metrics["mean_kl"] * steps)
            all_top1 += metrics["top1_matches"]
            all_top5 += metrics["top5_matches"]
            all_steps += steps
            if target_ok:
                ref_nll_sum += math.log(metrics["ref_ppl"]) * steps
                cand_nll_sum += math.log(metrics["cand_ppl"]) * steps

        summary: dict[str, Any] = {
            "steps": all_steps,
            "mean_kl": float(sum(all_kl) / all_steps) if all_steps else 0.0,
            "top1_match_rate": float(all_top1 / all_steps) if all_steps else 1.0,
            "top5_match_rate": float(all_top5 / all_steps) if all_steps else 1.0,
        }
        if ref_nll_sum > 0.0 and cand_nll_sum > 0.0 and all_steps > 0:
            ref_ppl = math.exp(ref_nll_sum / all_steps)
            cand_ppl = math.exp(cand_nll_sum / all_steps)
            summary["ref_ppl"] = ref_ppl
            summary["cand_ppl"] = cand_ppl
            summary["ppl_delta_pct"] = (cand_ppl - ref_ppl) / ref_ppl * 100.0
        return {
            "suite_source": str(args.suite) if args.suite else "builtin_holdout_ids",
            "ref_adaptive": bool(ref_meta["adaptive_split_k"]),
            "cand_adaptive": bool(cand_meta["adaptive_split_k"]),
            "summary": summary,
            "per_prompt": per_prompt,
        }


def _try_tokenize(tokenizer_path: Path | None, text: str) -> list[int] | None:
    if tokenizer_path is None or not tokenizer_path.exists():
        return None
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return None
    tok = Tokenizer.from_file(str(tokenizer_path))
    return [int(x) for x in tok.encode(text).ids]


def _run_needle_eval(args: argparse.Namespace) -> dict[str, Any]:
    env = dict(os.environ)
    env.pop("HSA_OVERRIDE_GFX_VERSION", None)
    max_len = max(args.lengths)
    capacity = max_len + args.needle_max_tokens + 256
    cand_extra = list(args.cand_arg) if args.cand_arg else ["--adaptive-split-k"]

    tok_path = args.tokenizer if args.tokenizer else Path(".local/target/tokenizer.json")
    passkey_text = " 739154 "
    needle_text = f"The secret verification passkey is{passkey_text}."
    query_text = "Repeat the secret verification passkey digits:"
    tok_needle = _try_tokenize(tok_path, needle_text)
    tok_query = _try_tokenize(tok_path, query_text)
    tok_key = _try_tokenize(tok_path, passkey_text.strip())
    using_text = tok_needle is not None and tok_query is not None and tok_key is not None
    if using_text:
        needle_ids, query_ids, expected_ids = tok_needle, tok_query, tok_key
    else:
        needle_ids = [15000, 15001, 15002, 15003, 15004]
        query_ids = [15000, 15001]
        expected_ids = [15002, 15003, 15004]

    cases: list[dict[str, Any]] = []
    cmd = [
        str(args.cand_binary),
        "--model",
        str(args.model),
        "--kv-mode",
        args.kv_mode,
        "--capacity",
        str(capacity),
        "--chunk",
        str(args.chunk),
        "--serve",
        "--warmup",
        *cand_extra,
    ]
    payloads = []
    meta_cases = []
    for length in args.lengths:
        for depth in args.depths:
            prompt, pos = build_needle_prompt(length, depth, needle_ids, query_ids)
            payloads.append(
                json.dumps({"reset": True, "ids": prompt, "max_tokens": args.needle_max_tokens})
            )
            meta_cases.append({"length": length, "depth": depth, "needle_pos": pos})

    res = subprocess.run(
        cmd,
        env=env,
        input="\n".join(payloads) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    rows = [json.loads(line) for line in res.stdout.strip().splitlines() if line.strip()]
    hits = 0
    for meta, row in zip(meta_cases, rows):
        out_ids = row.get("out_ids", [])
        # Exact contiguous match of expected passkey tokens in generated output.
        found = any(
            out_ids[i : i + len(expected_ids)] == expected_ids
            for i in range(max(0, len(out_ids) - len(expected_ids) + 1))
        )
        hits += int(found)
        cases.append(
            {
                **meta,
                "found": found,
                "prefill_tok_s": row.get("prefill_tok_s"),
                "decode_tok_s": row.get("decode_tok_s"),
                "ttft_ms": row.get("ttft_ms"),
                "out_ids": out_ids,
            }
        )
    recall = float(hits / len(cases)) if cases else 0.0
    return {
        "mode": "tokenized_text" if using_text else "synthetic_token_ids",
        "expected_ids": expected_ids,
        "cases": cases,
        "hits": hits,
        "total": len(cases),
        "recall_rate": recall,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dist", "needle", "all"), default="dist")
    parser.add_argument("--model", type=Path, default=Path(".local/glimmer-target.mi50"))
    parser.add_argument("--ref-binary", type=Path, default=Path("build-native-hip/muse-run"))
    parser.add_argument("--cand-binary", type=Path, default=Path("build-native-hip/muse-run"))
    parser.add_argument("--ref-arg", action="append", default=[])
    parser.add_argument("--cand-arg", action="append", default=[])
    parser.add_argument("--kv-mode", choices=("q4", "fp16"), default="q4")
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--capacity", type=int, default=8192)
    parser.add_argument("--gen-tokens", type=int, default=64)
    parser.add_argument("--suite", type=Path, default=None)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--lengths", type=int, nargs="+", default=[8192, 32768, 131072])
    parser.add_argument("--depths", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    parser.add_argument("--needle-max-tokens", type=int, default=16)
    parser.add_argument("--max-mean-kl", type=float, default=0.05)
    parser.add_argument("--max-ppl-delta-pct", type=float, default=2.0)
    parser.add_argument("--min-needle-recall", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    dist_result = None
    needle_result = None
    if args.mode in ("dist", "all"):
        dist_result = _run_dist_eval(args, _load_suite(args))
    if args.mode in ("needle", "all"):
        needle_result = _run_needle_eval(args)

    verdict = evaluate_verdict(
        dist_result["summary"] if dist_result else None,
        needle_result if needle_result else None,
        max_mean_kl=args.max_mean_kl,
        max_ppl_delta_pct=args.max_ppl_delta_pct,
        min_needle_recall=args.min_needle_recall,
    )
    report = {
        "mode": args.mode,
        "kv_mode": args.kv_mode,
        "chunk": args.chunk,
        "dist": dist_result,
        "needle": needle_result,
        "verdict": verdict,
    }
    text = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if verdict["verdict"] != "refuted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
