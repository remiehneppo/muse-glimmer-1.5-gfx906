"""Measure cold prompt and 128 incremental decode steps on the same GPU."""

import argparse
import json
import os
import statistics
import subprocess
from pathlib import Path


def native(binary, model, runs, adaptive):
    cmd = [
        binary,
        "--model",
        model,
        "--capacity",
        "16384",
        "--chunk",
        "512",
        "--serve",
        "--temp",
        "0",
        "--warmup",
    ]
    if adaptive:
        cmd.append("--adaptive-split-k")
    samples = {}
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as p:
        warmup = {
            "ids": [200000] + [200 + j % 193 for j in range(511)],
            "max_tokens": 2,
            "reset": True,
        }
        print(json.dumps(warmup), file=p.stdin, flush=True)
        if json.loads(p.stdout.readline())["prefill_tokens_run"] != 512:
            raise RuntimeError("warmup failed")
        for length, repeats in [
            (1, runs),
            (128, runs),
            (512, runs),
            (8192, runs),
        ]:
            ids = [200000] + [200 + j % 193 for j in range(length - 1)]
            tokens = 129 if length in (1, 8192) else 2
            for _ in range(repeats):
                request = {"ids": ids, "max_tokens": tokens, "reset": True}
                print(json.dumps(request), file=p.stdin, flush=True)
                row = json.loads(p.stdout.readline())
                if (
                    row["prefill_tokens_run"] != length
                    or row["generated_tokens"] != tokens
                ):
                    raise RuntimeError(f"cache hit or early stop at {length} tokens")
                if length > 1:
                    samples.setdefault(f"pp{length}", []).append(row["prefill_tok_s"])
                if tokens == 129:
                    depth = 0 if length == 1 else length
                    samples.setdefault(f"tg128_d{depth}", []).append(
                        row["decode_tok_s"]
                    )
        p.stdin.close()
    return samples


def llama(binary, model, runs):
    cmd = [
        binary,
        "-m",
        model,
        "-lm",
        "none",
        "-ngl",
        "99",
        "-fa",
        "1",
        "-ctk",
        "q4_0",
        "-ctv",
        "q4_0",
        "-b",
        "2048",
        "-ub",
        "512",
        "-r",
        str(runs),
        "-o",
        "json",
    ]
    rows = []
    for prompt, depth in [("128,512,8192", "0"), ("0", "8192")]:
        rows.extend(
            json.loads(
                subprocess.check_output(
                    cmd + ["-p", prompt, "-n", "128", "-d", depth], text=True
                )
            )
        )
    return rows


def compare(rows, samples):
    result = {}
    for row in rows:
        key = f"pp{row['n_prompt']}" if row["n_prompt"] else f"tg128_d{row['n_depth']}"
        values = samples[key]
        baseline = row["samples_ts"]
        if len(values) != len(baseline):
            raise ValueError(f"unequal trial counts for {key}")
        gain = statistics.mean(values) / statistics.mean(baseline) - 1
        result[key] = {
            "llama": baseline,
            "muse": values,
            "gain_pct": round(gain * 100, 2),
        }
    if result.keys() != samples.keys():
        raise ValueError("missing llama-bench cases")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", required=True)
    parser.add_argument(
        "--llama", default="../llama.cpp/build-rocm-7.14-gfx906/bin/llama-bench"
    )
    parser.add_argument("--muse", default="build-native-hip/muse-run")
    parser.add_argument("--model", default=".local/glimmer-target.mi50")
    parser.add_argument("--runs", type=int, default=2)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("at least two trials required")
    os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)
    rows = llama(args.llama, args.gguf, args.runs)
    report = {"llama_commit": rows[0]["build_commit"], "gguf": Path(args.gguf).name}
    for adaptive in (False, True):
        samples = native(args.muse, args.model, args.runs, adaptive)
        report["adaptive" if adaptive else "fixed"] = compare(rows, samples)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
