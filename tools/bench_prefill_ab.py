"""Alternate two resident MI50 builds, forcing cold prefills and checking greedy IDs."""

import argparse
import json
import os
import statistics
import subprocess
from contextlib import ExitStack


def measure(proc, length, trial):
    prompt = [100 + trial] + [200 + j % 193 for j in range(length - 1)]
    print(
        json.dumps({"ids": prompt, "max_tokens": 2, "reset": True}),
        file=proc.stdin,
        flush=True,
    )
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError(
            "muse-run exited before replying. Both models must fit in VRAM."
        )
    row = json.loads(line)
    if "out_ids" not in row or row["prefill_tokens_run"] != length:
        raise RuntimeError(row)
    return row["ttft_ms"], row["out_ids"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", default="build-native-hip/muse-run")
    parser.add_argument("--model", default=".local/glimmer-target.mi50")
    parser.add_argument("--lengths", nargs="+", type=int, default=[512, 128, 256, 513])
    parser.add_argument("--runs", type=int, default=12)
    args = parser.parse_args()
    if args.runs < 2 or args.runs % 2 or min(args.lengths) < 1:
        parser.error("use positive lengths and an even number of trials")
    env = os.environ.copy()
    env.pop("HSA_OVERRIDE_GFX_VERSION", None)
    with ExitStack() as stack:
        models = []
        for path in (args.candidate, args.baseline):
            cmd = [
                path,
                "--model",
                args.model,
                "--capacity",
                str(max(8192, max(args.lengths) + 2)),
                "--chunk",
                "512",
                "--adaptive-split-k",
                "--serve",
                "--temp",
                "0",
                "--warmup",
            ]
            proc = stack.enter_context(
                subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                    env=env,
                )
            )
            measure(proc, 512, 0)
            models.append(proc)
        for length in args.lengths:
            times = [[], []]
            for trial in range(args.runs):
                ids = []
                for index in (trial % 2, 1 - trial % 2):
                    ms, generated = measure(models[index], length, trial)
                    ids.append(generated)
                    times[index].append(ms)
                if ids[0] != ids[1]:
                    raise ValueError(f"token mismatch at {length=} {trial=}")
            candidate, baseline = [length * 1000 / statistics.median(t) for t in times]
            print(
                json.dumps(
                    {
                        "tokens": length,
                        "candidate_ms": times[0],
                        "baseline_ms": times[1],
                        "candidate_tok_s": candidate,
                        "baseline_tok_s": baseline,
                        "gain_pct": 100 * (candidate / baseline - 1),
                        "tokens_equal": True,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
