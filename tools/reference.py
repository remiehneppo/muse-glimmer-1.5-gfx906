"""Independent CPU fixture generator for the pinned text model, never a CLI fallback."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np

from .index import HEADER, HEADER_SHA, SHA, SIZE, read_index

SHARD_ROWS = 16
IDS = [200000, 158616, 124927, 13, 1787, 3763, 140680, 200008]
FREQ = (500000.0 ** (-np.arange(64, dtype=np.float64) / 64)).astype("f4")


def unpack(rows):
    """[N, blocks, 144] -> integer codes and positive alpha/beta per group."""
    d = rows[..., :4].view("<f2").astype("f4")
    m = rows[..., 4:16]
    lo = np.concatenate([m[..., :4] & 63, (m[..., 8:] & 15) | (m[..., :4] >> 6 << 4)], -1)
    hi = np.concatenate([m[..., 4:8] & 63, (m[..., 8:] >> 4) | (m[..., 4:8] >> 6 << 4)], -1)
    q = rows[..., 16:].reshape(*rows.shape[:-1], 4, 32)
    q = np.stack([q & 15, q >> 4], -2).reshape(len(rows), -1, 32)
    return q, (lo * d[..., :1]).reshape(len(rows), -1), (hi * d[..., 1:]).reshape(len(rows), -1)


def dequant(rows):
    q, a, b = unpack(rows)
    return (q * a[..., None] - b[..., None]).reshape(len(rows), -1)


def quant(x):
    x = np.asarray(x, dtype="f4").reshape(len(x), -1, 32)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite activation")
    peak = abs(x).max(-1)
    raw = peak / 127
    with np.errstate(over="ignore"):
        dx = raw.astype("<f2")
    if np.any((peak > 0) & ((dx <= 0) | ~np.isfinite(dx))):
        raise ValueError("unrepresentable scale")
    y = x / np.where(peak == 0, 1, raw)[..., None]
    # Adding 0.5 before floor would round the float just below 0.5 up.
    base = np.floor(abs(y))
    codes = np.copysign(base + (abs(y) - base >= 0.5), y).clip(-127, 127).astype("i1")
    return codes, dx, codes.sum(-1, dtype=np.int16)


def dot(rows, act):
    return group_dot(*unpack(rows), act)


def group_dot(q, alpha, beta, act):
    codes, dx, sums = act
    dx = dx.astype("f4")
    result = np.empty((len(codes), len(q)), dtype="f4")
    for m, x in enumerate(codes):
        d = np.einsum("ngj,gj->ng", q, x, dtype=np.int32)
        result[m] = (alpha * dx[m] * d.astype("f4") - beta * (dx[m] * sums[m])).sum(-1)
    return result


def rms(x, w=1, eps=1e-5):
    return x / np.sqrt(np.mean(x * x, -1, keepdims=True) + eps) * w


def rotate(x, positions):
    angle = np.asarray(positions, dtype="f4")[:, None, None] * FREQ
    c, s = np.cos(angle), np.sin(angle)
    a, b = x[..., ::2], x[..., 1::2]
    return np.stack([a * c - b * s, a * s + b * c], -1).reshape(x.shape)


def attention(q, k, v, local):
    result = np.empty_like(q)
    for i in range(len(q)):
        span = slice(max(0, i - 2047) if local else 0, i + 1)
        scores = np.einsum("hgd,thd->hgt", q[i].reshape(2, 16, 128), k[span]) / np.sqrt(np.float32(128))
        p = np.exp(scores - scores.max(-1, keepdims=True))
        result[i] = np.einsum("hgt,thd->hgd", p / p.sum(-1, keepdims=True), v[span]).reshape(32, 128)
    return result.reshape(len(q), -1)


def sigmoid(x):
    z = np.exp(-abs(x))
    return np.where(x >= 0, 1, z) / (1 + z)


def mapped(file):
    if (
        os.fstat(file.fileno()).st_size != SIZE
        or hashlib.sha256(file.read(HEADER)).hexdigest() != HEADER_SHA
    ):
        raise ValueError("invalid GGUF size or header")
    file.seek(0)
    digest = hashlib.sha256()
    while data := file.read(8 << 20):
        digest.update(data)
    if digest.hexdigest() != SHA:
        raise ValueError("GGUF SHA256 mismatch")
    return {
        name[:-7]: np.memmap(
            file,
            mode="r",
            offset=offset,
            dtype="u1" if n > 1 else "<f4",
            shape=(n, k // 256, 144) if n > 1 else (k,),
        )
        for name, (k, n, offset, _) in read_index().items()
    }


def linear(w, x, native):
    act = quant(x) if native else None
    y = np.empty((len(x), len(w)), dtype="f4")
    for r in range(0, len(w), 256):
        rows = w[r : r + 256]
        y[:, r : r + 256] = dot(rows, act) if native else x @ dequant(rows).T
    return y


KV8 = np.dtype([("dx", "<f2"), ("codes", "i1", (32,))])


def kv_roundtrip(x, mode, local):
    """Simulate the two storage formats before computing attention on the CPU."""
    if mode == "P1" or (mode == "QG" and local):
        with np.errstate(over="raise"):
            return x.astype("f2").astype("f4")
    if mode not in ("QG", "Q"):
        raise ValueError("unknown KV mode")
    codes, scale, _ = quant(x)
    # Device order for one of K or V is [head, slot, four 34-byte blocks].
    cache = np.empty((2, len(x), 4), dtype=KV8)
    by_token = cache.swapaxes(0, 1)
    by_token["dx"] = scale.reshape(len(x), 2, 4)
    by_token["codes"] = codes.reshape(len(x), 2, 4, 32)
    return (by_token["codes"] * by_token["dx"].astype("f4")[..., None]).reshape(x.shape)


def block(w, i, x, native, save, kv="P1"):
    """Update the residual in place and capture selected block outputs."""
    prefix = f"blk.{i}."

    def proj(name, inp):
        return linear(w[prefix + name], inp, native)

    u = rms(x, w[prefix + "attn_norm"])
    q = rms(proj("attn_q", u).reshape(-1, 32, 128), w[prefix + "attn_q_norm"])
    k = rms(proj("attn_k", u).reshape(-1, 2, 128), w[prefix + "attn_k_norm"])
    v = proj("attn_v", u).reshape(-1, 2, 128)
    local = i % 4 != 3
    if local:
        q, k = (rotate(a, range(len(x))) for a in (q, k))
    k, v = (kv_roundtrip(a, kv, local) for a in (k, v))
    a = attention(q, k, v, local) * sigmoid(proj("attn_gate", u))
    x += rms(proj("attn_output", a), w[prefix + "post_attention_norm"], 1e-8)
    b = rms(x, w[prefix + "ffn_norm"])
    gate = proj("ffn_gate", b)
    z = gate * sigmoid(gate) * proj("ffn_up", b)
    x += rms(proj("ffn_down", z), w[prefix + "post_ffw_norm"], 1e-8)
    if not np.isfinite(x).all():
        raise ValueError(f"nonfinite residual at layer {i}")
    if i in (0, 1, 2, 3, 48, 51):
        for name, value in {"x": x, "q": q, "k": k, "v": v, "b": b, "z": z}.items():
            save[prefix + name] = value.copy()
        for name, value in [("b", b), ("z", z)]:
            for key, arr in zip(("codes", "dx", "sum"), quant(value)):
                save[prefix + name + "." + key] = arr
        for role in ("ffn_gate", "ffn_up", "ffn_down"):
            save[prefix + role] = w[prefix + role][:2].copy()


def forward(w, ids, native, save, kv="P1"):
    x = rms(dequant(w["token_embd"][ids]))
    for i in range(52):
        block(w, i, x, native, save, kv)
        print(f"layer {i} ok", flush=True)
    return rms(x, w["output_norm"])


def teacher(w, x, ids, native, batch=SHARD_ROWS):
    for start in range(0, len(x), batch):
        logits = 20 * np.tanh(
            linear(w, x[start : start + batch], native) * (np.float32(0.196116135) / np.float32(20))
        )
        if not np.isfinite(logits).all():
            raise ValueError("nonfinite logits")
        # The final row of each non-final chunk predicts the next chunk's first ID.
        targets = ids[start + 1 : start + len(logits) + 1]
        l = logits[: len(targets)].astype("f8")
        nll = np.logaddexp.reduce(l, axis=1) - l[np.arange(len(targets)), targets]
        yield logits, nll


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--native", action="store_true", help="W4A8 projections")
    parser.add_argument("--kv", choices=["P1", "QG", "Q"], default="P1")
    parser.add_argument("--ids", type=Path, help="whitespace separated IDs")
    args = parser.parse_args()
    if args.kv != "P1" and not args.native:
        parser.error("QG/Q require --native to isolate KV error")
    ids = np.array(list(map(int, args.ids.read_text().split())) if args.ids else IDS, dtype=np.int64)
    if not 1 <= len(ids) <= 1048576 or np.any((ids < 0) | (ids >= 202048)):
        parser.error("invalid prompt")
    with args.model.open("rb") as file:
        weights = mapped(file)
        args.output.mkdir(parents=True, exist_ok=False)
        save = {"ids": ids, "native": args.native, "sha": SHA, "kv": args.kv}
        x = forward(weights, ids, args.native, save, args.kv)
        np.savez(args.output / "blocks.npz", **save)
        for i, (logits, nll) in enumerate(teacher(weights["output"], x, ids, args.native)):
            np.savez(args.output / f"head-{i}.npz", logits=logits, nll=nll)
            print("greedy", logits.argmax(-1))


if __name__ == "__main__":
    main()
