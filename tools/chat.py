"""Offline text frontend. The native executable consumes and returns IDs."""

import argparse
import datetime
import hashlib
import json
import subprocess
from pathlib import Path

from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import render_jinja_template

HASHES = {
    "tokenizer.json": "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
    "tokenizer_config.json": "69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f",
    "chat_template.jinja": "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3",
}


class Frontend:
    def __init__(self, folder):
        def checked(name):
            data = (folder / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != HASHES[name]:
                raise ValueError(f"wrong SHA256 for {name}")
            return data.decode()

        self.tokenizer = Tokenizer.from_str(checked("tokenizer.json"))
        self.bos = json.loads(checked("tokenizer_config.json"))["bos_token"]
        self.template = checked("chat_template.jinja")

    def encode(self, content, date):
        texts, _ = render_jinja_template(
            conversations=[[{"role": "user", "content": content}]],
            chat_template=self.template,
            tools=None,
            add_generation_prompt=True,
            bos_token=self.bos,
            reasoning_effort="low",
            current_date=date,
        )
        ids = self.tokenizer.encode(texts[0], add_special_tokens=False).ids
        if ids[:1] != [200000] or ids.count(200000) != 1:
            raise ValueError("invalid BOS")
        return ids


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("prompt")
    p.add_argument("--date", type=datetime.date.fromisoformat, default=datetime.date.today())
    p.add_argument("--engine", default="build-hip/muse")
    p.add_argument("--model", help="omit for tokenizer-only output")
    p.add_argument("--tokens", type=int, default=128)
    args = p.parse_args()
    try:
        frontend = Frontend(args.folder)
        ids = frontend.encode(args.prompt, args.date.isoformat())
        if not args.model:
            print(*ids)
            return
        run = subprocess.run(
            [args.engine, args.model, str(args.tokens)],
            check=True,
            input=" ".join(map(str, ids)),
            text=True,
            stdout=subprocess.PIPE,
        )
        reply = list(map(int, run.stdout.split()))
        if reply and reply[-1] in (200001, 200008):
            reply.pop()
        print(frontend.tokenizer.decode(reply, skip_special_tokens=False))
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
