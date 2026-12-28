"""Measure a last-chunk edit in one live target session against a cold replay."""

import argparse
import json
import os
import subprocess
from pathlib import Path


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=int, default=8192)
    parser.add_argument("--binary", default="build-native-hip/muse-run")
    parser.add_argument("--model", default=".local/glimmer-target.mi50")
    parser.add_argument("--tokenizer", default=".local/target/tokenizer.json")
    args = parser.parse_args()
    if args.prefix < 512 or args.prefix % 512:
        parser.error("--prefix must be a positive multiple of 512")

    source = Path("src/engine.hpp").read_text()
    tokenizer = Tokenizer.from_file(args.tokenizer)
    code = tokenizer.encode(source).ids
    if args.prefix > len(code):
        parser.error(f"source contains only {len(code)} tokens")
    prefix = code[: args.prefix]
    prompts = [
        prefix + tokenizer.encode("\n// " + question).ids[1:]
        for question in (
            "Explain how the KV cache works.",
            "Explain how the KV cache handles a sliding window.",
        )
    ]
    requests = [
        {"ids": ids, "session_id": "agent", "temp": 0, "max_tokens": 32, "reset": reset}
        for ids, reset in ((prompts[0], False), (prompts[1], False), (prompts[1], True))
    ]
    cmd = [
        args.binary,
        "--model",
        args.model,
        "--serve",
        "--adaptive-split-k",
        "--capacity",
        str(args.prefix + 512),
        "--chunk",
        "512",
        "--kv-cache-ram-mib",
        "0",
        "--kv-cache-vram-mib",
        "0",
    ]
    env = os.environ.copy()
    env.pop("HSA_OVERRIDE_GFX_VERSION", None)
    result = subprocess.run(
        cmd,
        check=False,
        input="".join(json.dumps(req) + "\n" for req in requests),
        text=True,
        capture_output=True,
        env=env,
    )
    if result.returncode:
        raise RuntimeError(result.stderr)
    first, warm, cold = map(json.loads, result.stdout.splitlines())
    for row, req, reused in zip((first, warm, cold), requests, (0, args.prefix, 0)):
        if row.get("prefill_tokens_run") != len(req["ids"]) - reused:
            raise RuntimeError(f"unexpected prefix reuse: {row}")
    if not warm["out_ids"] or warm["out_ids"] != cold["out_ids"]:
        raise RuntimeError("greedy tokens differ after tail edit")
    print(
        json.dumps(
            {
                "prefix": args.prefix,
                "suffix": warm["prefill_tokens_run"],
                "generated": warm["generated_tokens"],
                "greedy_exact": True,
                "edit_ttft_ms": warm["ttft_ms"],
                "cold_ttft_ms": cold["ttft_ms"],
                "speedup": round(cold["ttft_ms"] / warm["ttft_ms"], 2),
            }
        )
    )


if __name__ == "__main__":
    main()
