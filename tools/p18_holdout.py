"""Build the pinned bilingual P18 integration prompt."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from .p17_prompt import REVISION, TOKENIZER_SHA256


def prompt():
    from tokenizers import Tokenizer

    path = Path(".local/target/tokenizer.json")
    if hashlib.sha256(path.read_bytes()).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("unexpected tokenizer")
    tokenizer = Tokenizer.from_file(str(path))
    files = ("README.md", "src/plan.hpp", "tools/server.py")
    sources = [
        subprocess.check_output(["git", "show", f"{REVISION}:{name}"], text=True)
        for name in files
    ]

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    prefix = [
        200000,
        *encode("Đọc mã nguồn để giải thích cách quản lý phiên.\n" + sources[0]),
    ]
    code = encode("\n".join(sources[1:]))
    if len(prefix) < 512 or len(code) < 3584:
        raise ValueError("insufficient holdout text")
    return prefix[:512] + code[:3584]


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(prompt()))
