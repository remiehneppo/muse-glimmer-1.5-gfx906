"""Compare greedy decode paths after a real coding suffix on neutral long-context KV."""

import argparse
import hashlib
import json
import os
import subprocess
from itertools import zip_longest

from .bench_p14 import MODES, TASKS, benchmark_cases


def check_run(row, size, suffix, reference):
    ids = row["out_ids"]
    if (row["synthetic_prefix_tokens"] != size - suffix or row["prompt_tokens"] != size
            or row["prefill_tokens_run"] != suffix):
        raise ValueError("probe did not reuse exactly the synthetic prefix")
    if not ids or len(ids) != row["generated_tokens"]:
        raise ValueError("invalid output length")
    if reference is not None:
        for index, (wanted, actual) in enumerate(zip_longest(reference, ids)):
            if wanted != actual:
                raise ValueError(f"greedy mismatch at token {index + 1}: {wanted} vs {actual}")
    return ids


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="build-native-hip/muse-run")
    parser.add_argument("--task", choices=TASKS, default="complete")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--sizes", nargs="+", choices=[131072, 262144], type=int,
                        default=[131072, 262144])
    parser.add_argument("--modes", nargs="+", choices=list(MODES)[1:],
                        default=["lookup", "dflash", "hybrid"])
    args = parser.parse_args()
    if not 2 <= args.tokens <= 512:
        parser.error("generate 2..512 tokens")
    os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)
    tokenizer = Tokenizer.from_file(".local/target/tokenizer.json")
    _, prompt, _ = benchmark_cases(tokenizer, 8192, [args.task])[0]
    suffix = prompt[-2048:]
    digest = hashlib.sha256(json.dumps(suffix).encode()).hexdigest()
    for size in args.sizes:
        reference = None
        for mode in ["target", *args.modes]:
            cmd = [args.binary, "--model", ".local/glimmer-target.mi50", "--probe-generation",
                   "--probe-pos", str(size), "--capacity", str(size + 512), "--chunk", "512",
                   "--max-tokens", str(args.tokens), "--adaptive-split-k",
                   "--ids", ",".join(map(str, suffix)), *MODES[mode]]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
            if proc.returncode:
                raise RuntimeError(f"{mode} failed at {size} with exit code {proc.returncode}")
            row = json.loads(proc.stdout)
            try:
                ids = check_run(row, size, len(suffix), reference)
            except ValueError as error:
                raise ValueError(f"{mode} at {size}: {error}") from error
            if reference is None:
                reference = ids
            print(json.dumps(dict(row, variant=mode, task=args.task, suffix_sha256=digest,
                                  greedy_exact=True)), flush=True)


if __name__ == "__main__":
    main()
