"""Compare pinned Meta chat fixtures against both the template and raw tokenizer."""

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer
from transformers import AutoTokenizer

from .checkpoint import REVISION, TOKENIZER, verify

FIXTURE = Path(__file__).parents[1] / "tests" / "chat.json"


def check(root):
    verify(root, TOKENIZER)
    fixture = json.loads(FIXTURE.read_text())
    if fixture["revision"] != REVISION:
        raise ValueError("fixture revision mismatch")
    meta = AutoTokenizer.from_pretrained(root, local_files_only=True)
    raw = Tokenizer.from_file(str(root / "tokenizer.json"))
    ids = (
        len(meta),
        meta.bos_token_id,
        meta.eos_token_id,
        meta.pad_token_id,
        raw.token_to_id("<|eot|>"),
    )
    if ids != (202048, 200000, 200001, 200018, 200008):
        raise ValueError(f"unexpected tokenizer IDs {ids}")
    for case in fixture["cases"]:
        text = meta.apply_chat_template(
            case["messages"], tokenize=False, **fixture["options"]
        )
        tokens = raw.encode(text, add_special_tokens=False).ids
        if text != case["text"] or tokens != case["ids"]:
            raise ValueError(f"fixture mismatch: {case['name']}")
        if (
            tokens[0] != 200000
            or tokens.count(200000) != 1
            or 200001 in tokens
            or tokens[-1] != 200008
        ):
            raise ValueError("invalid BOS/EOS/EOT")
        print(case["name"], len(tokens))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    check(parser.parse_args().root)
