"""Replay streamed greedy generations across a prompt edit and a branch restore."""

import argparse
import json
import os
import signal
import subprocess

from .bench_p14 import MODES, prompts


def stream(proc, ids, tokens, cancel_after=None):
    request = dict(ids=ids, session_id="agent", max_tokens=tokens, temp=0,
                   stream=True, request_id="replay")
    proc.stdin.write(json.dumps(request) + "\n")
    proc.stdin.flush()
    emitted = []
    for line in proc.stdout:
        row = json.loads(line)
        if "token" in row:
            emitted.append(row["token"])
            if len(emitted) == cancel_after:
                proc.send_signal(signal.SIGUSR1)
        elif emitted and emitted == row.get("out_ids"):
            return row
        else:
            raise RuntimeError(f"stream mismatch or request error: {row}")
    raise RuntimeError("unexpected worker exit")


def main():
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", default="build-native-hip/muse-run")
    p.add_argument("--size", type=int, default=3072)
    p.add_argument("--tokens", type=int, default=48)
    p.add_argument("--edit-distance", type=int, default=992)
    p.add_argument("--budgets", type=int, nargs="+", default=[512, 1024, 2048])
    p.add_argument("--modes", choices=MODES, nargs="+", default=["lookup", "cost", "hybrid"])
    p.add_argument("--schedule", choices=["adaptive", "fixed", "both"], default="both")
    p.add_argument("--check-cancel", action="store_true")
    p.add_argument("--allow-miss", action="store_true", help="measure cold fallback on eviction")
    args = p.parse_args()
    if not 1 <= args.edit_distance <= args.size - 512 or not 1 <= args.tokens <= 512:
        p.error("leave at least 512 prefix tokens and generate 1..512 tokens")
    os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)
    tokenizer = Tokenizer.from_file(".local/target/tokenizer.json")
    _, original, _ = next(prompts(tokenizer, args.size, ["complete"]))
    edited = original.copy()
    offset = args.size - args.edit_distance
    edited[offset] = 321 if edited[offset] != 321 else 322
    for fixed in (False, True):
        if args.schedule != "both" and fixed != (args.schedule == "fixed"):
            continue
        refs = {}
        runs = [("target", 0)] + [(m, b) for m in args.modes for b in args.budgets]
        for mode, budget in runs:
            flags = list(MODES[mode])
            if budget:
                flags.extend(["--agent-checkpoints", "--kv-cache-vram-mib", str(budget)])
            if not fixed:
                flags.append("--adaptive-split-k")
            cmd = [args.binary, "--model", ".local/glimmer-target.mi50", "--serve",
                   "--chunk", "512", "--capacity", str(args.size + 512), *flags]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True) as proc:
                for case, ids in enumerate((original, edited, original)):
                    row = stream(proc, ids, args.tokens)
                    exact = refs.setdefault(case % 2, row["out_ids"]) == row["out_ids"]
                    print(json.dumps(dict(row, variant=mode, case=case, fixed=fixed,
                                          budget_mib=budget, greedy_exact=exact)), flush=True)
                    if not exact:
                        raise RuntimeError(f"greedy mismatch for {mode}, case {case}")
                    if case == 1 and budget and not int(not args.allow_miss) <= row["cached_tokens"] <= offset:
                        raise RuntimeError("edited prefix not restored correctly")
                if args.check_cancel:
                    partial = stream(proc, original, 256, cancel_after=2)
                    prefix = partial["out_ids"]
                    if len(prefix) >= 256 or prefix[:args.tokens] != refs[0][:len(prefix)]:
                        raise RuntimeError("unexpected output during cancellation")
                    retry = stream(proc, original, args.tokens)
                    if retry["out_ids"] != refs[0]:
                        raise RuntimeError("greedy mismatch after cancellation")
                    appended = stream(proc, original + refs[0][:8], min(args.tokens, 32))
                    if refs.setdefault("append", appended["out_ids"]) != appended["out_ids"]:
                        raise RuntimeError("greedy mismatch after append")
                    print(json.dumps(dict(variant=mode, fixed=fixed, budget_mib=budget,
                                          cancelled_after=len(prefix), retry_exact=True,
                                          append_exact=True)), flush=True)
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError("muse-run failed")


if __name__ == "__main__":
    main()
