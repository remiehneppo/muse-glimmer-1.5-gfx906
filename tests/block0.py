"""Measure numerical drift in Muse's first group on pinned slices of the GGUF."""

import argparse
import hashlib
import io
from pathlib import Path

import numpy as np

from tools.index import read_index
from tools.reference import IDS, block, dequant, group_dot, rms, unpack

# First hash includes the header, output and embedding. Further blocks are
# individually pinned because GGUF stores layers in lexicographic order.
HASHES = [
    "9bbaab2d65c9cc1e86453e2b16736cf51604cd48dea11fea05e2498428f1e3f6",
    "6fd81c108d6879f61c50fce58f9887dce29fc52bc6126334fed9fbafdae703b4",
    "31e96380feba95b079de73bd5c58230ad103027b8fddff713f39aaf07fb858b6",
    "74bd0a332d675d297fdff52195e285eaea70cb7be382745bb41673b6deab91d4",
]


def load_layers(file, layers):
    table = read_index()
    weights = {}
    for i in range(layers):
        prefix = f"blk.{i}."
        start = table[prefix + "attn_norm.weight"][2] if i else 0
        _, _, pos, length = table[prefix + "attn_v.weight"]
        data = np.memmap(file, mode="r", dtype="u1", offset=start, shape=(pos + length - start,))
        if hashlib.sha256(data).hexdigest() != HASHES[i]:
            raise ValueError(f"block {i} experiment SHA256 mismatch")
        for name, (k, n, pos, length) in table.items():
            if name.startswith(prefix) or (i == 0 and name == "token_embd.weight"):
                raw = data[pos - start : pos - start + length]
                weights[name[:-7]] = raw.view("<f4") if n == 1 else raw.reshape(n, k // 256, 144)
    return weights


def folding_error(weights, act):
    """Isolate K06 FP16 coefficient rounding with identical K03 activation codes."""
    failed = 0
    worst = 0.0
    for start in range(0, len(weights), 256):
        q, alpha, beta = unpack(weights[start : start + 256])
        base = group_dot(q, alpha, beta, act)
        with np.errstate(over="raise", invalid="raise"):
            a = alpha.astype("f2").astype("f4")
            b = beta.astype("f2").astype("f4")
            folded = group_dot(q, a, b, act)
        error = abs(base - folded)
        if not np.isfinite(error).all():
            raise ValueError("nonfinite comparison")
        failed += int(np.count_nonzero(error > 1e-4 * (1 + abs(base))))
        worst = max(worst, float(error.max()))
    return failed, worst


def experiment(weights, layers, fold, kv, trace_test):
    outputs = []
    for native, mode in [(kv != "P1", "P1"), (True, kv)]:
        save = {}
        x = rms(dequant(weights["token_embd"][IDS]))
        for i in range(layers):
            block(weights, i, x, native, save, mode)
        outputs.append(save)
    if trace_test:
        from tests.test_trace import replay
        from tools.trace import check_layer

        for chunk in (1, 5, len(IDS)):
            stream = io.BytesIO(replay(trace_test, outputs[1], len(IDS), range(layers), chunk))
            for start in range(0, len(IDS), chunk):
                for i in range(layers):
                    check_layer(stream, outputs[1], i, start, min(chunk, len(IDS) - start))
            if stream.read(1):
                raise ValueError("extra records")
            print(f"CPU K03 and trace replay passed for chunk={chunk}")
    for i in range(layers):
        prefix = f"blk.{i}."
        for role in ("q", "k", "v", "b", "z", "x"):
            a, b = (s[prefix + role].ravel().astype("f8") for s in outputs)
            distance = np.linalg.norm(a - b) / np.linalg.norm(a)
            cosine = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
            if not np.isfinite([distance, cosine]).all():
                raise ValueError("invalid block output")
            print(
                f"{prefix}{role} relative_l2={distance:.9f} cosine={cosine:.9f}",
                flush=True,
            )
        if fold:
            for role in ("ffn_gate", "ffn_up", "ffn_down"):
                source = "z" if role == "ffn_down" else "b"
                act = tuple(
                    outputs[1][prefix + source + "." + key] for key in ("codes", "dx", "sum")
                )
                w = weights[prefix + role]
                failed, worst = folding_error(w, act)
                print(
                    f"{prefix}{role} fp16_failed={failed}/{len(IDS) * len(w)} max_abs={worst:.9g}",
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("gguf", type=Path)
    parser.add_argument("--layers", type=int, default=1, choices=range(1, len(HASHES) + 1))
    parser.add_argument("--trace-test", type=Path, help="C++ CPU trace-test executable")
    parser.add_argument("--fold", action="store_true")
    parser.add_argument(
        "--kv",
        choices=["P1", "QG", "Q"],
        default="P1",
        help="QG/Q compare native cache to P1, otherwise compare W4A8 to dequant",
    )
    args = parser.parse_args()
    if args.fold and args.kv != "P1":
        parser.error("coefficient comparison requires P1")
    print(
        "baseline=dequant-P1 candidate=W4A8-P1"
        if args.kv == "P1"
        else f"baseline=W4A8-P1 candidate=W4A8-{args.kv}"
    )
    with args.gguf.open("rb") as f:
        experiment(
            load_layers(f, args.layers),
            args.layers,
            args.fold,
            args.kv,
            args.trace_test,
        )


if __name__ == "__main__":
    main()
