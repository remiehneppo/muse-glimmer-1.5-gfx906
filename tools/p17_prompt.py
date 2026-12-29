"""Regenerate the real-text P17 throughput prompt from a pinned repository snapshot."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

REVISION = "91d1b8d48871db2b25651da025b7fffa74f0e121"
PROMPT_SHA256 = "4e399c5929d4fc79582fa27d5ae2e4cd568c3bdfc5010041390a713f28711173"
TOKENIZER_SHA256 = "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(".local/p17/prompt.json"))
    parser.add_argument("--tokenizer", type=Path, default=Path(".local/target/tokenizer.json"))
    args = parser.parse_args()
    if hashlib.sha256(args.tokenizer.read_bytes()).hexdigest() != TOKENIZER_SHA256:
        parser.error("unexpected tokenizer SHA-256")

    def git(*argv):
        return subprocess.check_output(["git", *argv], text=True)

    paths = git("ls-tree", "-r", "--name-only", REVISION, "src", "tools", "tests", "docs")
    content = "\n".join(
        git("show", f"{REVISION}:{path}")
        for path in sorted(paths.splitlines())
        if path.endswith((".cpp", ".hpp", ".py", ".md"))
    )
    tokens = Tokenizer.from_file(str(args.tokenizer)).encode(content, add_special_tokens=False)
    data = json.dumps(tokens.ids[:262144]).encode()
    if hashlib.sha256(data).hexdigest() != PROMPT_SHA256:
        parser.error("P17 token IDs differ from the pinned prompt")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists() and args.out.read_bytes() != data:
        parser.error(f"refusing to replace a different prompt at {args.out}")
    args.out.write_bytes(data)
    print(PROMPT_SHA256, args.out)


if __name__ == "__main__":
    main()
