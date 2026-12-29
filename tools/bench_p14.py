"""Single-agent cold ABBA replay. Output one JSON object per measured turn."""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import threading
import time
from pathlib import Path

from .mi50_telemetry import find_mi50_card, sample_device

TASKS = {
    "read": "Explain the context overflow checks in Plan::validate.",
    "complete": "Complete the following C++ definition verbatim.\ninline void Plan::validate(",
    "edit": "Rewrite Plan::validate to report the invalid token index.",
    "diff": "Write a unified diff adding a negative reserve test for Plan.",
    "json": 'Emit a JSON read_file call for src/plan.hpp using {"name": ..., "arguments": {"path": ...}}.',
    "tool": "User: Inspect Plan.\nAssistant: read_file(src/plan.hpp)\nTool result:\n",
}
ASSISTANT = ["--assistant", ".local/glimmer-assistant.mi50", "--draft-block", "adaptive"]
MODES = {
    "target": [],
    "lookup": ["--prompt-lookup"],
    "dflash": ASSISTANT,
    "cost": ["--prompt-lookup", "--draft-policy", "cost"],
    "hybrid": ASSISTANT + ["--prompt-lookup", "--draft-policy", "cost"],
}


def prompts(tokenizer, size, tasks, *, pinned=False):
    def source(name):
        path = f"src/{name}.hpp"
        if pinned:
            # Replay the original benchmark independently of engine changes.
            revision = "4e859620eb42c77edbc133e1d082f59803dc4871"
            try:
                return subprocess.check_output(["git", "show", f"{revision}:{path}"],
                                               text=True, stderr=subprocess.DEVNULL)
            except (FileNotFoundError, subprocess.CalledProcessError):
                pass  # Source archive or shallow clone. The ID manifest still applies.
        return Path(path).read_text()

    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    plan = source("plan")
    names = (
        ("workspace", "generation", "gemv", "gemm", "session_cache")
        if pinned
        else ("workspace", "prefix", "gemm", "session_cache")
    )
    context = encode("".join(source(name) for name in names))
    for task in tasks:
        suffix = TASKS[task]
        if task == "tool":
            suffix += plan + "\nUser: Which inputs throw?\nAssistant:"
        else:
            suffix = "\n// src/plan.hpp\n" + plan + "\n// " + suffix
        tail = encode(suffix)
        if len(tail) > size:
            raise ValueError("context too short for workload")
        ids = (context * (1 + size // len(context)))[:size - len(tail)] + tail
        digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        yield task, ids, digest


def benchmark_cases(tokenizer, size, tasks):
    manifest = json.loads(Path(__file__).with_name("p14_prompts.json").read_text())
    cases = list(prompts(tokenizer, size, tasks, pinned=True))
    for task, _, digest in cases:
        if digest != manifest[str(size)][task]:
            raise ValueError(
                f"prompt ID mismatch for {task} at {size}. Check the pinned tokenizer "
                "and source files against commit 4e85962 before benchmarking."
            )
    return cases


def measure(proc, req, device):
    stop = threading.Event()
    powers = []

    def sample():
        while not stop.is_set():
            watts = sample_device(device)["power_w"]
            if watts is not None:
                powers.append(watts)
            stop.wait(.02)

    worker = threading.Thread(target=sample)
    worker.start()
    try:
        start = time.perf_counter()
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        seconds = time.perf_counter() - start
        if not line:
            raise RuntimeError("muse-run exited early")
        row = json.loads(line)
        if "error" in row:
            raise RuntimeError(row)
    finally:
        stop.set()
        worker.join()
    watts = statistics.mean(powers) if powers else None
    row.update(task_ms=seconds * 1000, power_w=watts,
               output_tok_j=row["generated_tokens"] / (watts * seconds) if watts else None,
               kv_reuse=1 - row["prefill_tokens_run"] / len(req["ids"]))
    return row


def main():
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", default="build-native-hip/muse-run")
    p.add_argument("--size", type=int, choices=[8192, 32768, 65536, 131072], default=8192)
    p.add_argument("--candidate", choices=MODES, default="lookup")
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--rounds", type=int)
    p.add_argument("--baseline-only", action="store_true")
    p.add_argument("--fixed", action="store_true")
    args = p.parse_args()
    os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)
    if args.rounds is not None and args.rounds < 1:
        p.error("--rounds must be positive")
    if not 1 <= args.tokens <= 512:
        p.error("--tokens must be in 1..512")
    cases = benchmark_cases(Tokenizer.from_file(".local/target/tokenizer.json"), args.size, args.tasks)
    device = find_mi50_card()
    order = ["target"] if args.baseline_only else ["target", args.candidate, args.candidate, "target"]
    rounds = args.rounds or (3 if args.size == 8192 else 1)
    refs = {}
    for index, mode in enumerate(order * rounds):
        cmd = [args.binary, "--model", ".local/glimmer-target.mi50", "--serve",
               "--capacity", str(args.size + 512), "--chunk", "512", *MODES[mode]]
        if not args.fixed:
            cmd.append("--adaptive-split-k")
        with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            # Exclude model load and runtime initialization from request energy.
            measure(proc, dict(ids=[42], temp=0, max_tokens=2, reset=True), device)
            for task, ids, digest in cases:
                row = measure(proc, dict(ids=ids, temp=0, max_tokens=args.tokens, reset=True), device)
                exact = refs.setdefault(digest, row["out_ids"]) == row["out_ids"]
                print(json.dumps(dict(row, workload=task, prompt_sha256=digest, run=index,
                                      variant=mode, fixed=args.fixed, greedy_exact=exact)), flush=True)
                if not exact:
                    raise RuntimeError(f"greedy mismatch on {task}")
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("muse-run failed")


if __name__ == "__main__":
    main()
