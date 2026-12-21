"""Invalid inputs must fail before HIP initialization, even on a CPU-only host."""

import subprocess
import sys

if __name__ == "__main__":
    for options, tokens, expected in [
        (["1"], "", "empty input"),
        (["1"], "202048", "invalid token ID"),
        (["1"], "-1", "invalid token ID"),
        (["1"], "1 2.3", "expected integer"),
        (["1", "2"], "1 2", "context overflow"),
        (["1", "8", "9"], "1", "chunk"),
        (["1", "8", "1", "other"], "1", "unknown KV"),
        (["trace"], "", "empty input"),
        (["bench"], "1 " * 128, "invalid input"),
        (["0"], "1", "generation limit"),
    ]:
        run = subprocess.run(
            [sys.argv[1], "unused.gguf", *options],
            text=True,
            input=tokens,
            check=False,
            capture_output=True,
        )
        if run.returncode != 1 or expected not in run.stderr or run.stdout:
            raise RuntimeError(f"{options}: {run.stderr}")
