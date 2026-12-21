"""Generate the only supported GGUF index."""

import csv
import hashlib
import io
import sys
from pathlib import Path

CSV_HASH = "4aec83ccfcff779c01462e304e2f42b9c8140aab0d7058d6bb5c76ab9da66f1e"
HEADER = 13_123_680
SIZE = 15_686_273_120
SHA = "638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa"
HEADER_SHA = "e9d70ae23254f1115229549006d8c8a48af76df94a811e3e5d294cbb676ce963"
CSV = Path(__file__).resolve().parents[1] / "muse-glimmer-ud-q4_k_xl-tensors.csv"


def shapes():
    result = {"output": (6656, 202048), "token_embd": (6656, 202048), "output_norm": (6656, 1)}
    block = {
        "attn_q": (6656, 4096),
        "attn_gate": (6656, 4096),
        "attn_k": (6656, 256),
        "attn_v": (6656, 256),
        "attn_output": (4096, 6656),
        "ffn_up": (6656, 19968),
        "ffn_gate": (6656, 19968),
        "ffn_down": (19968, 6656),
        "attn_norm": (6656, 1),
        "post_attention_norm": (6656, 1),
        "ffn_norm": (6656, 1),
        "post_ffw_norm": (6656, 1),
        "attn_q_norm": (128, 1),
        "attn_k_norm": (128, 1),
    }
    for i in range(52):
        result.update({f"blk.{i}.{name}": shape for name, shape in block.items()})
    return {k + ".weight": v for k, v in result.items()}


def validate(rows):
    expected, result, pos = shapes(), {}, HEADER
    for name, dtype, k, n, offset, size in rows:
        k, n, offset, size = map(int, (k, n, offset, size))
        if expected.pop(name, None) != (k, n):
            raise ValueError(f"duplicate or wrong tensor shape: {name}")
        if dtype != ("F32" if n == 1 else "Q4_K") or (n != 1 and k % 256):
            raise ValueError(f"wrong format: {name}")
        length = k * 4 if n == 1 else k // 256 * 144 * n
        if offset != pos or size != length or offset + size > SIZE:
            raise ValueError(f"wrong byte range: {name}")
        result[name] = k, n, offset, size
        pos += size
    if expected or pos != SIZE:
        raise ValueError("incomplete index")
    return result


def read_index(path=CSV):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != CSV_HASH:
        raise ValueError("CSV revision mismatch (preserve CRLF)")
    rows = csv.reader(io.StringIO(data.decode("ascii")))
    next(rows)
    return validate(rows)


if __name__ == "__main__":
    table = read_index()
    Path(sys.argv[1]).write_text(
        "".join(
            f'{{"{name}", {k}, {n}, {offset}ULL, {size}ULL}},\n'
            for name, (k, n, offset, size) in table.items()
        )
    )
