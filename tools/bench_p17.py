"""Greedy streaming replay on four real-text prompts, one engine at a time."""

import argparse
import hashlib
import itertools
import json
import math
import os
import subprocess
import time
from pathlib import Path

from .bench_longctx import digest, load_ids
from .bench_p14 import MODES

TASKS = {
    "code": "Write a Python generator yielding the first n Fibonacci numbers. Include two unit tests.",
    "chat": "Chào bạn, mình sắp chuyển nhà. Hãy gợi ý danh sách việc cần làm trước khi chuyển.",
    "reasoning": "A train goes 120 km at 60 km/h and returns at 40 km/h. Explain the average speed.",
    "tool": "Read src/plan.hpp using the read_file tool.",
}
READ_FILE = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a repository file.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}


def cases(lengths, path):
    from tokenizers import Tokenizer

    from .server import MetaAtemTemplate

    tok = Tokenizer.from_file(".local/target/tokenizer.json")
    template = MetaAtemTemplate()
    context = load_ids(path, max(lengths)) if max(lengths) else []
    for task, question in TASKS.items():
        text = template.render(
            [{"role": "user", "content": question}],
            tools=[READ_FILE] if task == "tool" else None,
            reasoning_effort="low",
            current_date="2026-12-29",
        )
        ids = tok.encode(text, add_special_tokens=False).ids
        for length in lengths:
            if length and length < len(ids):
                raise ValueError(f"length {length} too short for {task}")
            # Insert a unique document after BOS, keeping the task and generation suffix intact.
            prompt = ids[:1] + context[: length - len(ids)] + ids[1:] if length else ids
            yield task, prompt


def request(proc, ids, count, rid):
    req = {
        "request_id": rid,
        "ids": ids,
        "temp": 0,
        "max_tokens": count,
        "reset": True,
        "stream": True,
    }
    start = time.perf_counter()
    print(json.dumps(req), file=proc.stdin, flush=True)
    emitted = []
    arrivals = []
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("engine exited before final event")
        row = json.loads(line)
        if "error" in row or row.get("request_id") != rid:
            raise RuntimeError(f"unexpected event: {row}")
        if "token" not in row:
            break
        arrivals.append(time.perf_counter())
        emitted.append(row["token"])
    if (
        not emitted
        or row.get("out_ids") != emitted
        or row.get("generated_tokens") != len(emitted)
    ):
        raise RuntimeError("stream differs from final output")
    if row.get("prefill_tokens_run") != len(ids):
        raise RuntimeError("incomplete cold prefill")
    row["task_ms"] = 1000 * (time.perf_counter() - start)
    row["first_event_ms"] = 1000 * (arrivals[0] - start)
    if len(arrivals) > 1:
        # Record actual stream gaps, including bursts after a draft verification.
        gaps = sorted(1000 * (b - a) for a, b in itertools.pairwise(arrivals))
        row["event_gap_p95_ms"] = gaps[math.ceil(0.95 * len(gaps)) - 1]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="build-native-hip/muse-run")
    parser.add_argument("--ids", type=Path, default=Path(".local/p17/prompt.json"))
    parser.add_argument(
        "--lengths", type=int, nargs="+", default=[0], help="0 means task only"
    )
    parser.add_argument("--tokens", type=int, default=32)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fixed-blocks", action="store_true")
    modes.add_argument(
        "--integration",
        action="store_true",
        help="compare dense target against dense Gate/Up fusion + adaptive DFlash",
    )
    args = parser.parse_args()
    if (
        min(args.lengths) < 0
        or args.tokens < 2
        or max(args.lengths) + args.tokens > 1048576
    ):
        parser.error("invalid context or generation length")
    prompts = list(cases(args.lengths, args.ids))
    capacity = max(512, max(len(ids) for _, ids in prompts) + args.tokens)
    variants = {name: MODES[name] for name in ("target", "lookup", "dflash", "hybrid")}
    if args.integration:
        variants = {
            "target": MODES["target"],
            "fusion_dflash": ["--fuse-gate-up", *MODES["dflash"]],
        }
    if args.fixed_blocks:
        for block in (4, 8, 16):
            variants[f"block{block}"] = [*MODES["dflash"][:-1], str(block)]
    refs = {}
    sha = hashlib.sha256(Path(args.binary).read_bytes()).hexdigest()
    os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)
    for run, name in enumerate([*variants, *reversed(variants)]):
        cmd = [
            args.binary,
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
            str(capacity),
            *variants[name],
        ]
        with subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        ) as proc:
            request(proc, [42], 2, "warmup")
            for index, (task, ids) in enumerate(prompts):
                row = request(proc, ids, args.tokens, f"case-{run}-{index}")
                if (
                    args.integration
                    and name == "fusion_dflash"
                    and not row.get("dflash")
                ):
                    raise RuntimeError("requested DFlash was bypassed")
                key = digest(ids)
                if refs.setdefault(key, row["out_ids"]) != row["out_ids"]:
                    raise RuntimeError(
                        f"greedy mismatch on {task} at {len(ids)} with {name}"
                    )
                row.update(
                    run=run,
                    task=task,
                    variant=name,
                    binary_sha256=sha,
                    command=cmd,
                    prompt_sha256=key,
                    greedy_exact=True,
                    stream_exact=True,
                )
                print(json.dumps(row), flush=True)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("engine exited unsuccessfully")


if __name__ == "__main__":
    main()
