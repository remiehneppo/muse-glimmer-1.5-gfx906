"""Reproduce P17 integration inputs and validate the two dense profiles."""

import argparse
import hashlib
import json
import math
import statistics
import subprocess
from pathlib import Path

from .bench_longctx import digest
from .bench_p14 import MODES
from .bench_p17 import READ_FILE, TASKS, cases
from .p17_prompt import REVISION, TOKENIZER_SHA256

DOMAINS = ("vi", "cpp", "python", "chat", "tool")
ORDER = ("target", "fusion_dflash", "fusion_dflash", "target")


def inputs(path, context):
    from tokenizers import Tokenizer

    from .server import MetaAtemTemplate

    tokenizer = Path(".local/target/tokenizer.json")
    if hashlib.sha256(tokenizer.read_bytes()).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("unexpected target tokenizer")
    tok = Tokenizer.from_file(str(tokenizer))
    template = MetaAtemTemplate()
    path.mkdir(parents=True, exist_ok=True)
    task, prompt = next(cases([32768], context))
    if task != "code":
        raise ValueError("expected code task")
    (path / "code.json").write_text(json.dumps(prompt))
    suite = {}
    for name, source in (
        ("vi", "README.md"),
        ("cpp", "src/plan.hpp"),
        ("python", "tools/progress.py"),
    ):
        text = subprocess.check_output(
            ["git", "show", f"{REVISION}:{source}"], text=True
        )
        ids = [200000, *tok.encode(text, add_special_tokens=False).ids]
        suite[name] = {
            "source": f"{REVISION}:{source}",
            "ids": ids[:161],
            "prefix_len": 128,
        }
    for task in ("chat", "tool"):
        response = {
            "role": "assistant",
            "content": "Hãy đặt lịch xe trước, rồi đóng gói từng phòng. Bạn nên đánh dấu đồ dễ vỡ và để riêng giấy tờ, thuốc cùng đồ dùng cho đêm đầu tiên.",
        }
        if task == "tool":
            response = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": "src/plan.hpp"}),
                        },
                    }
                ],
            }
        text = template.render(
            [{"role": "user", "content": TASKS[task]}, response],
            tools=[READ_FILE] if task == "tool" else None,
            reasoning_effort="low",
            current_date="2026-12-29",
            add_generation_prompt=False,
        )
        ids = tok.encode(text, add_special_tokens=False).ids
        # Preserve the answer and the last complete 64-row tiles of context.
        prefix = ((len(ids) - 33) // 64) * 64
        suite[task] = {
            "source": "ATEM",
            "ids": [ids[0], *ids[-(prefix + 32) :]],
            "prefix_len": prefix,
        }
    for name, spec in suite.items():
        if spec["prefix_len"] < 64 or len(spec["ids"]) != spec["prefix_len"] + 33:
            raise ValueError(f"invalid prompt for {name}")
    (path / "quality-input.json").write_text(json.dumps(suite))


def compare(rows, tokens):
    """Reject incomplete ABBA pairs and compare metrics within the same prompt."""
    if tuple(x["variant"] for x in rows) != ORDER:
        raise ValueError("expected one ABBA sequence")
    if (
        len({x["prompt_sha256"] for x in rows}) != 1
        or len({x["ids_sha"] for x in rows}) != 1
    ):
        raise ValueError("changed prompt or greedy output")
    for row in rows:
        if row["n_out"] != tokens or row["prefill_tokens_run"] != row["prompt_tokens"]:
            raise ValueError("truncated generation or warm prefix")
        if (row["variant"] == "fusion_dflash") != bool(row.get("dflash")):
            raise ValueError("unexpected draft source")
        if row.get("dflash"):
            expired = max(0, row["prompt_tokens"] - 2048) // 512 * 512
            if row.get("dflash_skipped_prefill_tokens") != expired:
                raise ValueError("assistant window coverage mismatch")
    report = {}
    metrics = (
        "task_ms",
        "ttft_ms",
        "decode_tok_s",
        "decode_p50_ms",
        "decode_p95_ms",
        "peak_vram_mib",
    )
    if tokens == 32:
        metrics += ("first_event_ms", "event_gap_p95_ms")
    for key in metrics:
        if any(not math.isfinite(x[key]) or x[key] <= 0 for x in rows):
            raise ValueError(f"invalid measurement: {key}")
        a, b = (
            statistics.median(x[key] for x in rows if x["variant"] == v)
            for v in ORDER[:2]
        )
        report[key] = {"target": a, "fusion_dflash": b, "change_pct": 100 * (b - a) / a}
    return report


def assess(prompts, table):
    """Screen each task separately. These checks alone cannot qualify a preset."""
    short = [v for k, v in table.items() if k != "code-32768"]
    if set(prompts) != set(DOMAINS) or not short:
        raise ValueError("missing quality or short replay cases")
    return {
        "quality": all(
            m["steps"] == 32
            and m["mean_kl"] <= 0.05
            and abs(m["ppl_delta_pct"]) <= 2
            and m["top1_match_rate"] >= 0.99
            and m["first_greedy_divergence"] is None
            for m in prompts.values()
        ),
        "short_task_time": all(v["task_ms"]["change_pct"] <= 2 for v in short),
        "short_ttft": all(v["ttft_ms"]["change_pct"] <= 2 for v in short),
        "short_first_event": all(v["first_event_ms"]["change_pct"] <= 2 for v in short),
        "short_decode": all(v["decode_tok_s"]["change_pct"] >= -2 for v in short),
    }


def summarize(path):
    long = json.loads((path / "long.json").read_text())
    if long["base_sha256"] != long["binary_sha256"] or not long["greedy_exact"]:
        raise ValueError("long replay is not an exact same-build comparison")
    fusion = ["--fuse-gate-up", *MODES["dflash"]]
    if (
        long["base_command"][1:]
        != [
            "--model",
            ".local/glimmer-target.mi50",
            "--capacity",
            "32897",
            "--chunk",
            "512",
            "--serve",
            "--warmup",
            "--adaptive-split-k",
        ]
        or long["command"][1:] != long["base_command"][1:] + fusion
        or long["prompt_sha256"] != digest(json.loads((path / "code.json").read_text()))
    ):
        raise ValueError("long command or input mismatch")
    buckets = {"code-32768": []}
    for row in long["rows"]:
        if (
            row["prompt_tokens"] != 32768
            or row["prompt_sha256"] != long["prompt_sha256"]
        ):
            raise ValueError("unexpected long context")
        buckets["code-32768"].append(
            dict(row, variant={"base": "target", "new": "fusion_dflash"}[row["build"]])
        )
    short = []
    for line in (path / "short.jsonl").read_text().splitlines():
        row = json.loads(line)
        if (
            not (row["greedy_exact"] and row["stream_exact"])
            or row["binary_sha256"] != long["binary_sha256"]
        ):
            raise ValueError("stream mismatch or different build")
        output = row.pop("out_ids")
        if len(output) != row["generated_tokens"] or row["command"][1:] != [
            "--model",
            ".local/glimmer-target.mi50",
            "--serve",
            "--warmup",
            "--chunk",
            "512",
            "--adaptive-split-k",
            "--inv-shift",
            "8",
            "--capacity",
            "1056",
            *(fusion if row["variant"] == "fusion_dflash" else []),
        ]:
            raise ValueError("unexpected stream length or command")
        row.update(ids_sha=digest(output), n_out=len(output))
        key = row["task"] + ("-1024" if row["prompt_tokens"] == 1024 else "-task")
        if row["prompt_tokens"] > 1024:
            raise ValueError("unexpected short context")
        buckets.setdefault(key, []).append(row)
        short.append(row)
    if set(buckets) != {"code-32768"} | {
        f"{t}-{suffix}" for t in TASKS for suffix in ("1024", "task")
    }:
        raise ValueError("missing workload")
    table = {
        k: compare(v, 129 if k == "code-32768" else 32) for k, v in buckets.items()
    }
    quality = json.loads((path / "quality.json").read_text())
    prompts = quality["dist"]["per_prompt"]
    if (
        set(prompts) != set(DOMAINS)
        or quality["candidate"]["sha256"] != long["binary_sha256"]
        or quality["reference"]["args"] != ["--adaptive-split-k"]
        or quality["candidate"]["args"] != ["--adaptive-split-k", "--fuse-gate-up"]
        or quality["suite"]["sha256"]
        != hashlib.sha256((path / "quality-input.json").read_bytes()).hexdigest()
    ):
        raise ValueError("missing domain or different quality build")
    checks = assess(prompts, table)
    dflash = json.loads((path / "dflash.json").read_text())
    checks["assistant_ring"] = (
        dflash["dflash_parity_ok"]
        and dflash["ring_wrap_2048_exact"]
        and dflash["verified_skipped_prefill_tokens"] > 0
    )
    previous = path / "full-commit.json"
    runs = {}
    if previous.exists():
        full = json.loads(previous.read_text())
        if (
            full["prompt_sha256"] != long["prompt_sha256"]
            or full["command"][1:] != long["command"][1:]
            or not full["greedy_exact"]
            or full["summary"]["32768-new"]["ids_sha"]
            != long["summary"]["32768-new"]["ids_sha"]
            or any(r.get("dflash_skipped_prefill_tokens", 0) != 0 for r in full["rows"])
        ):
            raise ValueError("incompatible full-commit control")
        runs["full_commit_control"] = full
    return {
        "checks": checks,
        "dflash": dflash,
        **runs,
        "summary": table,
        "long": long,
        "short": short,
        "quality": quality,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("inputs", "report"))
    ap.add_argument("path", type=Path)
    ap.add_argument("--context", type=Path, default=Path(".local/p17/prompt.json"))
    args = ap.parse_args()
    if args.action == "inputs":
        inputs(args.path, args.context)
    else:
        print(json.dumps(summarize(args.path), indent=1))


if __name__ == "__main__":
    main()
