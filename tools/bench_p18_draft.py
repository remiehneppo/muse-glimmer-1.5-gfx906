"""Measure DFlash policies on disjoint ATEM calibration and holdout requests."""

import argparse
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
from statistics import median

from .bench_longctx import digest
from .bench_p14 import measure
from .mi50_telemetry import find_mi50_card
from .p17_prompt import TOKENIZER_SHA256

PROMPTS = {
    "calibration": {
        "code": "Implement a C++20 LRU cache with capacity, get and put. Return only code.",
        "json": 'Return a JSON array of 10 sample build steps, each with keys "id", "command", "timeout_ms".',
        "vi": "Hãy giải thích cơ chế bộ nhớ đệm và cách thay thế phần tử ít dùng gần đây nhất.",
    },
    "holdout": {
        "code": "Write a Python function that merges overlapping intervals. Include three tests.",
        "json": "Generate JSON for a week of deliveries with date, city, parcel count and status for each day.",
        "vi": "Hãy viết hướng dẫn từng bước tìm nguyên nhân khiến một ứng dụng web phản hồi chậm.",
    },
}
MODES = ("target", "4", "8", "16", "timed", "adaptive", "cost")
ORDER = (
    *MODES,
    "cost",
    "adaptive",
    "target",
    "adaptive",
    "fixed4",
    "fixed4",
    "adaptive",
)


def inputs():
    from tokenizers import Tokenizer

    from .server import MetaAtemTemplate

    path = Path(".local/target/tokenizer.json")
    if hashlib.sha256(path.read_bytes()).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("unexpected tokenizer")
    tokenizer = Tokenizer.from_file(str(path))
    template = MetaAtemTemplate()
    cases = {}
    for split, prompts in PROMPTS.items():
        for task, prompt in prompts.items():
            text = template.render(
                [{"role": "user", "content": prompt}],
                reasoning_effort="low",
                current_date="2026-12-29",
                add_generation_prompt=True,
            )
            cases[split, task] = tokenizer.encode(text, add_special_tokens=False).ids
    return cases


def flags(mode):
    if mode == "target":
        return []
    if mode == "fixed4":
        return ["--assistant", ".local/glimmer-assistant.mi50", "--draft-block", "4"]
    block = mode if mode.isdigit() else "adaptive"
    args = ["--assistant", ".local/glimmer-assistant.mi50", "--draft-block", block]
    if mode == "cost":
        args.extend(["--draft-policy", "cost"])
    if mode != "adaptive":
        args.append("--profile-draft")
    return args


def schedule():
    for index, mode in enumerate(ORDER):
        if index >= len(ORDER) - 4:
            for task in PROMPTS["holdout"]:
                yield index, mode, "followup", task
            continue
        for split, tasks in PROMPTS.items():
            if split == "holdout" and mode not in ("target", "adaptive", "cost"):
                continue
            if split == "calibration" and index >= len(MODES):
                continue
            for task in tasks:
                yield index, mode, split, task


def summarize(rows, cases):
    references = {}
    groups = {}
    for row, expected in zip(rows, schedule(), strict=True):
        _index, mode, split, task = expected
        if tuple(row[k] for k in ("index", "variant", "split", "task")) != expected:
            raise ValueError(f"unexpected run order at {expected}")
        group = "holdout" if split == "followup" else split
        ids = cases[group, task]
        n = row["generated_tokens"]
        if (
            row["prompt_sha256"] != digest(ids)
            or row["prefill_tokens_run"] != len(ids)
            or n < 2
            or bool(row.get("dflash")) != (mode != "target")
        ):
            raise ValueError(f"invalid workload at {expected}")
        output = (n, row["output_sha256"])
        if references.setdefault((group, task), output) != output:
            raise ValueError(f"greedy mismatch at {expected}")
        if "--profile-draft" in flags(mode):
            if sum(row["block_cycles"].values()) != row["dflash_cycles"]:
                raise ValueError(f"inconsistent draft cycles at {expected}")
            for key in (
                "draft_fwd_ms",
                "draft_head_ms",
                "draft_selector_ms",
                "verify_ms",
                "rollback_ms",
                "prefill_commit_ms",
                "decode_commit_ms",
            ):
                if not math.isfinite(row[key]) or row[key] < 0:
                    raise ValueError(f"invalid {key} at {expected}")
        metrics = groups.setdefault(split, {}).setdefault(mode, {}).setdefault(task, [])
        metrics.append(
            (
                row["decode_ms"] / (n - 1),
                row["task_ms"],
                row["ttft_ms"],
                row["decode_p95_ms"],
                row.get("dflash_bypass_steps", 0),
            )
        )
    for modes in groups.values():
        for tasks in modes.values():
            for task, samples in tasks.items():
                tasks[task] = dict(
                    zip(
                        (
                            "decode_ms_per_token",
                            "task_ms",
                            "ttft_ms",
                            "decode_p95_ms",
                            "bypass_steps",
                        ),
                        (round(median(col), 3) for col in zip(*samples)),
                        strict=True,
                    )
                )
    return groups


def run(binary, tokens, start=0):
    cases = inputs()
    device = find_mi50_card()
    env = os.environ.copy()
    env.pop("HSA_OVERRIDE_GFX_VERSION", None)
    cmd = [
        str(binary),
        "--model",
        ".local/glimmer-target.mi50",
        "--serve",
        "--warmup",
        "--adaptive-split-k",
        "--capacity",
        "4096",
        "--chunk",
        "512",
    ]
    for index, mode in enumerate(ORDER[start:], start):
        with subprocess.Popen(
            [*cmd, *flags(mode)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        ) as proc:
            measure(
                proc, {"ids": [42], "max_tokens": 17, "temp": 0, "reset": True}, device
            )
            for planned, _, split, task in schedule():
                if planned != index:
                    continue
                ids = cases["holdout" if split == "followup" else split, task]
                row = measure(
                    proc,
                    {"ids": ids, "temp": 0, "max_tokens": tokens, "reset": True},
                    device,
                )
                out = row.pop("out_ids")
                if (
                    len(out) < 2
                    or len(out) != row["generated_tokens"]
                    or row["prefill_tokens_run"] != len(ids)
                ):
                    raise ValueError(f"invalid lengths for {mode}/{task}")
                row.update(
                    split=split,
                    task=task,
                    variant=mode,
                    index=index,
                    prompt_sha256=digest(ids),
                    output_sha256=digest(out),
                )
                print(json.dumps(row), flush=True)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError(f"{mode} exited with {proc.returncode}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--binary", type=Path, default=Path("build-native-hip/muse-run")
    )
    parser.add_argument(
        "--tokens", type=int, default=49, choices=range(3, 513), metavar="N"
    )
    parser.add_argument(
        "--report", type=Path, help="validate JSONL and report median timings"
    )
    args = parser.parse_args()
    if args.report:
        rows = [json.loads(line) for line in args.report.read_text().splitlines()]
        print(
            json.dumps({"summary": summarize(rows, inputs()), "rows": rows}, indent=1)
        )
    else:
        run(args.binary, args.tokens)
