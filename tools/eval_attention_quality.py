"""P9-04 attention quality gate: distribution drift (KL/PPL/top-k) and needle recall.

Compares default fixed-schedule attention against --adaptive-split-k (or an
alternate candidate binary/flags) using real prefill KV cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

VOCAB_SIZE = 202048

# Independent holdout real-text corpus distinct from Round 2 / P7 prompts.
_HOLDOUT_TEXTS: dict[str, str] = {
    "vi_holdout": (
        "Trong lịch sử phát triển kỹ thuật tính toán, việc tối ưu hóa băng thông bộ nhớ "
        "luôn đóng vai trò then chốt đối với hiệu năng suy luận của các mô hình ngôn ngữ lớn. "
        "Các kiến trúc đồ họa hiện đại sử dụng bộ nhớ xếp tầng tốc độ cao nhằm giảm độ trễ "
        "truy cập dữ liệu giữa các đơn vị xử lý song song và bộ đệm dùng chung trên từng cụm tính toán. "
        "Khi xử lý văn bản dài hàng chục nghìn token, chi phí đọc khóa và giá trị tăng tuyến tính "
        "theo chiều dài ngữ cảnh, đòi hỏi thuật toán chia khối hợp lý và kiểm soát sai số số học chặt chẽ. "
        "Việc đánh giá chất lượng cần thực hiện trên tập dữ liệu độc lập bao gồm tiếng Việt, "
        "tiếng Anh và mã nguồn để đảm bảo tính ổn định lâu dài.\n"
    ),
    "en_holdout": (
        "Distributed systems engineering balances latency, throughput, and fault tolerance across "
        "heterogeneous compute nodes and interconnects. When evaluating numerical kernels on wide SIMD "
        "processors, small changes in floating-point reduction order can accumulate across dozens of "
        "transformer layers. A disciplined validation protocol separates synthetic microbenchmarks from "
        "realistic multi-domain workloads, checks perplexity drift and top-k token agreement against a "
        "fixed reference schedule, and verifies long-range retrieval across beginning, middle, and end "
        "positions of the context window. Memory residency limits and register pressure further shape "
        "which tiling strategies translate theoretical bandwidth into measured wall-clock speedups.\n"
    ),
    "py_holdout": (
        "from dataclasses import dataclass\n"
        "from typing import Sequence\n\n"
        "@dataclass(frozen=True)\n"
        "class WindowStats:\n"
        "    count: int\n"
        "    mean: float\n"
        "    peak: float\n\n"
        "def summarize_windows(values: Sequence[float], width: int) -> list[WindowStats]:\n"
        "    if width <= 0:\n"
        "        raise ValueError('width must be positive')\n"
        "    out: list[WindowStats] = []\n"
        "    for start in range(0, len(values), width):\n"
        "        chunk = values[start : start + width]\n"
        "        if not chunk:\n"
        "            continue\n"
        "        total = sum(chunk)\n"
        "        out.append(WindowStats(len(chunk), total / len(chunk), max(chunk)))\n"
        "    return out\n\n"
    ),
}

_NEEDLE_FILLER_TEXT = (
    "System telemetry record: routine inspection completed without anomalies across storage, "
    "networking, and cooling subsystems. Ambient airflow stayed steady while background batch "
    "jobs processed archived logs and generated summary tables for weekly capacity planning. "
    "No operator intervention was required during the reporting interval.\n"
)


def _try_load_tokenizer(tokenizer_path: Path | None) -> Any | None:
    if tokenizer_path is None or not tokenizer_path.exists():
        return None
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return None
    return Tokenizer.from_file(str(tokenizer_path))


def _tile_ids(seed_ids: list[int], total_len: int) -> list[int]:
    if not seed_ids:
        raise ValueError("seed_ids must not be empty")
    out: list[int] = [200000]
    while len(out) < total_len:
        need = total_len - len(out)
        out.extend(seed_ids[:need])
    return out


def _make_holdout_suite(
    tokenizer_path: Path | None = None,
    prefix_len: int = 4200,
    decode_steps: int = 64,
) -> dict[str, dict[str, Any]]:
    total_len = prefix_len + decode_steps + 1
    tok = _try_load_tokenizer(tokenizer_path)
    if tok is not None:
        suite: dict[str, dict[str, Any]] = {}
        for name, text in _HOLDOUT_TEXTS.items():
            encoded = [int(x) for x in tok.encode(text).ids]
            suite[name] = {
                "prefix_len": prefix_len,
                "source": "tokenized_text",
                "ids": _tile_ids(encoded, total_len),
            }
        return suite

    def seq(seed_ids: list[int], length: int, stride: int) -> list[int]:
        out = [200000] + list(seed_ids)
        idx = 0
        while len(out) < length:
            out.append(250 + ((idx * stride + 17) % 12000))
            idx += 1
        return out[:length]

    return {
        "vi_holdout": {
            "prefix_len": prefix_len,
            "source": "fallback_ids",
            "ids": seq(
                [45404, 2830, 12077, 7399, 2469, 25794, 30309, 26, 4376, 4029, 6365, 8727],
                total_len,
                37,
            ),
        },
        "en_holdout": {
            "prefix_len": prefix_len,
            "source": "fallback_ids",
            "ids": seq(
                [40, 104, 324, 10733, 159276, 1556, 198, 460, 695, 1327, 508, 1153],
                total_len,
                53,
            ),
        },
        "py_holdout": {
            "prefix_len": prefix_len,
            "source": "fallback_ids",
            "ids": seq(
                [1251, 5357, 2595, 1960, 277, 677, 831, 3721, 220, 30, 368, 3081],
                total_len,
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
    filler_ids: list[int] | None = None,
) -> tuple[list[int], int]:
    """Construct a haystack prompt of exact `length` with needle inserted at `depth`."""
    if not (0.0 <= depth <= 1.0):
        raise ValueError("depth must be in [0.0, 1.0]")
    overhead = 1 + len(needle_ids) + len(query_ids)
    if length < overhead:
        raise ValueError(f"length {length} smaller than needle+query overhead {overhead}")
    filler_total = length - overhead
    insert_at = int(round(filler_total * depth))
    if filler_ids:
        n_fill = len(filler_ids)
        before = [filler_ids[i % n_fill] for i in range(insert_at)]
        after = [filler_ids[(insert_at + i) % n_fill] for i in range(filler_total - insert_at)]
    else:
        before = [filler_base + (i % filler_period) for i in range(insert_at)]
        after = [
            filler_base + ((insert_at + i) % filler_period)
            for i in range(filler_total - insert_at)
        ]
    prompt = [200000] + before + list(needle_ids) + after + list(query_ids)
    if len(prompt) != length:
        raise AssertionError("needle prompt length drift")
    return prompt, 1 + insert_at


def match_passkey_output(
    out_ids: list[int],
    expected_ids: list[int],
    passkey_text: str | None = None,
    tokenizer: Any | None = None,
) -> tuple[bool, str | None]:
    """Match passkey by decoded text when tokenizer is available, else exact ID slice."""
    if tokenizer is not None and passkey_text is not None:
        decoded = tokenizer.decode(out_ids)
        return (passkey_text in decoded), decoded
    found = any(
        out_ids[i : i + len(expected_ids)] == expected_ids
        for i in range(max(0, len(out_ids) - len(expected_ids) + 1))
    )
    return found, None


def evaluate_verdict(
    dist_summary: dict[str, Any] | None,
    needle_summary: dict[str, Any] | None,
    max_mean_kl: float = 0.05,
    max_ppl_delta_pct: float = 2.0,
    min_needle_recall: float = 1.0,
    per_prompt: dict[str, dict[str, Any]] | None = None,
    min_top1: float = 0.99,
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

    if per_prompt is not None:
        if not per_prompt:
            checks["holdouts_present"] = False
            reasons.append("empty holdout suite")
        for name, metrics in per_prompt.items():
            for metric, passed in (
                ("mean_kl", metrics["mean_kl"] <= max_mean_kl),
                ("ppl_delta_pct", abs(metrics.get("ppl_delta_pct", math.inf)) <= max_ppl_delta_pct),
                ("top1_match_rate", metrics["top1_match_rate"] >= min_top1),
            ):
                checks[f"{name}.{metric}"] = passed
                if not passed:
                    reasons.append(f"{name}.{metric}={metrics.get(metric, 'missing')}")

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
            "min_top1": min_top1,
        },
        "checks": checks,
        "reasons": reasons,
    }


def _load_suite(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    if args.suite is not None:
        return json.loads(args.suite.read_text(encoding="utf-8"))
    tok_path = args.tokenizer if args.tokenizer else Path(".local/target/tokenizer.json")
    return _make_holdout_suite(
        tokenizer_path=tok_path,
        prefix_len=args.prefix_len,
        decode_steps=args.gen_tokens,
    )


def _write_prompts_file(path: Path, suite: dict[str, dict[str, Any]]) -> None:
    lines = []
    for name, spec in suite.items():
        ids = ",".join(str(int(x)) for x in spec["ids"])
        lines.append(f"{name}:{int(spec['prefix_len'])}:{ids}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _suite_capacity(suite: dict[str, dict[str, Any]], gen_tokens: int) -> int:
    return max(max(len(spec["ids"]), spec["prefix_len"] + gen_tokens) for spec in suite.values())


def _run_dist_eval(args: argparse.Namespace, suite: dict[str, dict[str, Any]]) -> dict[str, Any]:
    env = dict(os.environ)
    env.pop("HSA_OVERRIDE_GFX_VERSION", None)
    # Teacher forcing and greedy generation start from the same prefix in
    # separate runs. Reserving both tails can exceed the sparse 256K limit.
    capacity = max(args.capacity, args.chunk, _suite_capacity(suite, args.gen_tokens))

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
            eval_steps = min(steps, len(next_ids))
            target_ok = eval_steps > 0
            metrics = compute_distribution_metrics(
                ref_logits[:eval_steps] if target_ok else ref_logits,
                cand_logits[:eval_steps] if target_ok else cand_logits,
                next_ids[:eval_steps] if target_ok else None,
            )
            if target_ok and eval_steps != steps:
                metrics["logit_steps"] = steps
            metrics["first_greedy_divergence"] = first_divergence(
                rm["greedy_ids"], cm["greedy_ids"]
            )
            per_prompt[name] = metrics
            used = metrics["steps"]
            all_kl.append(metrics["mean_kl"] * used)
            all_top1 += metrics["top1_matches"]
            all_top5 += metrics["top5_matches"]
            all_steps += used
            if target_ok:
                ref_nll_sum += math.log(metrics["ref_ppl"]) * used
                cand_nll_sum += math.log(metrics["cand_ppl"]) * used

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
        sources = sorted({str(spec.get("source", "external")) for spec in suite.values()})
        return {
            "suite_source": str(args.suite) if args.suite else ",".join(sources),
            "prefix_len": args.prefix_len,
            "ref_adaptive": bool(ref_meta["adaptive_split_k"]),
            "cand_adaptive": bool(cand_meta["adaptive_split_k"]),
            "summary": summary,
            "per_prompt": per_prompt,
        }


def _try_tokenize(tokenizer_path: Path | None, text: str) -> list[int] | None:
    tok = _try_load_tokenizer(tokenizer_path)
    if tok is None:
        return None
    return [int(x) for x in tok.encode(text).ids]


def _run_needle_eval(args: argparse.Namespace) -> dict[str, Any]:
    env = dict(os.environ)
    env.pop("HSA_OVERRIDE_GFX_VERSION", None)
    cand_extra = list(args.cand_arg) if args.cand_arg else ["--adaptive-split-k"]

    tok_path = args.tokenizer if args.tokenizer else Path(".local/target/tokenizer.json")
    tok = _try_load_tokenizer(tok_path)
    passkey_text = "739154"
    needle_text = f"\nImportant note: The secret verification passkey is {passkey_text}.\n"
    query_text = (
        "\nQuestion: What is the secret verification passkey mentioned above?\n"
        "Answer: The secret verification passkey is"
    )
    if tok is not None:
        needle_ids = [int(x) for x in tok.encode(needle_text).ids]
        query_ids = [int(x) for x in tok.encode(query_text).ids]
        expected_ids = [int(x) for x in tok.encode(" " + passkey_text).ids]
        filler_ids: list[int] | None = [int(x) for x in tok.encode(_NEEDLE_FILLER_TEXT).ids]
        using_text = True
    else:
        needle_ids = [15000, 15001, 15002, 15003, 15004]
        query_ids = [15000, 15001]
        expected_ids = [15002, 15003, 15004]
        filler_ids = None
        using_text = False

    if args.needle_filler:
        filler_ids = json.loads(args.needle_filler.read_text())
        if not isinstance(filler_ids, list) or len(filler_ids) < max(args.lengths):
            raise ValueError("needle filler must be a token array covering the longest prompt")

    def run_batch(binary: Path, extra_args: list[str], cases_spec: list[tuple[int, float]]) -> list[dict[str, Any]]:
        cap = max(args.chunk, max(length for length, _ in cases_spec) + args.needle_max_tokens)
        cmd = [
            str(binary),
            "--model",
            str(args.model),
            "--kv-mode",
            args.kv_mode,
            "--capacity",
            str(cap),
            "--chunk",
            str(args.chunk),
            "--serve",
            "--warmup",
            *extra_args,
        ]
        payloads = []
        meta_cases = []
        for length, depth in cases_spec:
            prompt, pos = build_needle_prompt(
                length, depth, needle_ids, query_ids, filler_ids=filler_ids
            )
            payloads.append(
                json.dumps({"reset": True, "ids": prompt, "temp": 0, "max_tokens": args.needle_max_tokens})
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
        if len(rows) != len(meta_cases) or any(not row.get("out_ids") for row in rows):
            raise RuntimeError("incomplete needle results")
        out: list[dict[str, Any]] = []
        for meta, row in zip(meta_cases, rows):
            out_ids = row.get("out_ids", [])
            found, decoded = match_passkey_output(
                out_ids,
                expected_ids,
                passkey_text=passkey_text if using_text else None,
                tokenizer=tok if using_text else None,
            )
            entry: dict[str, Any] = {
                **meta,
                "found": found,
                "prefill_tok_s": row.get("prefill_tok_s"),
                "decode_tok_s": row.get("decode_tok_s"),
                "ttft_ms": row.get("ttft_ms"),
                "out_ids": out_ids,
            }
            if decoded is not None:
                entry["decoded_text"] = decoded
            out.append(entry)
        return out

    all_specs = [(length, depth) for length in args.lengths for depth in args.depths]
    cases = run_batch(args.cand_binary, cand_extra, all_specs)
    hits = sum(int(c["found"]) for c in cases)
    recall = float(hits / len(cases)) if cases else 0.0

    sanity_len = 8192 if 8192 in args.lengths else min(args.lengths)
    sanity_cases = run_batch(args.ref_binary, list(args.ref_arg), [(sanity_len, 0.5)])
    sanity_row = sanity_cases[0] if sanity_cases else None
    return {
        "mode": "tokenized_text" if using_text else "synthetic_token_ids",
        "passkey_text": passkey_text if using_text else None,
        "expected_ids": expected_ids,
        "fixed_sanity_length": sanity_len,
        "fixed_sanity_depth": 0.5,
        "fixed_sanity_found": bool(sanity_row["found"]) if sanity_row else False,
        "fixed_sanity_decoded": sanity_row.get("decoded_text") if sanity_row else None,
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
    parser.add_argument("--prefix-len", type=int, default=4200)
    parser.add_argument("--gen-tokens", type=int, default=64)
    parser.add_argument("--suite", type=Path, default=None)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--lengths", type=int, nargs="+", default=[8192, 32768, 131072])
    parser.add_argument("--depths", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    parser.add_argument("--needle-filler", type=Path, help="JSON token array, used without repetition")
    parser.add_argument("--min-top1", type=float, default=0.99)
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
        min_top1=args.min_top1,
        per_prompt=dist_result["per_prompt"] if dist_result else None,
    )
    def provenance(path):
        return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    report = {
        "reference": {**provenance(args.ref_binary), "args": args.ref_arg},
        "candidate": {**provenance(args.cand_binary), "args": args.cand_arg or ["--adaptive-split-k"]},
        "suite": provenance(args.suite) if args.suite else None,
        "needle_filler": provenance(args.needle_filler) if args.needle_filler else None,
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
