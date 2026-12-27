"""Measure MI50 startup in fresh processes. Cold runs evict only the model file."""

import argparse
import json
import os
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=Path(".local/glimmer-target.mi50")
    )
    parser.add_argument("--baseline")
    parser.add_argument("--candidate", default="build-native-hip/muse-run")
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument(
        "--cold",
        action="store_true",
        help="request file cache eviction before each run",
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    builds = {"candidate": args.candidate}
    if args.baseline:
        builds["baseline"] = args.baseline
    env = os.environ.copy()
    env.pop("HSA_OVERRIDE_GFX_VERSION", None)
    expected = None
    for trial in range(args.runs):
        for label in reversed(builds) if trial % 2 else builds:
            if args.cold:
                with args.model.open("rb") as file:
                    os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            result = subprocess.run(
                [builds[label], "--model", args.model, "--chunk", "512", "--serve"],
                env=env,
                input='{"ids":[200000,101],"max_tokens":1}\n',
                text=True,
                stdout=subprocess.PIPE,
                check=True,
            )
            row = json.loads(result.stdout)
            ids = row["out_ids"]
            if len(ids) != 1 or (expected is not None and ids != expected):
                raise ValueError(f"unexpected output from {label}: {ids}")
            expected = ids
            print(
                json.dumps(
                    {
                        "trial": trial,
                        "build": label,
                        "cold": args.cold,
                        "cold_start_ms": row["cold_start_ms"],
                        "out_ids": ids,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
