"""Short CPU traces for the grouped projection path of the pinned text model."""

import argparse
import ctypes
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .checkpoint import REVISION, Checkpoint, trace_source
from .decode import bf16_bits_to_fp32, decode_bf16, fp32_to_bf16_bits
from .kv import dequantize, quantize
from .quant import activation, group_sums, interleave, project
from .score import SHARD_ROWS

BASE = "model.language_model."
TRACE = (0, 1, 2, 3, 48, 51)
MODES = ("grouped",)
KERNEL_MODES = {"grouped": 1}


def bf16(x):
    return bf16_bits_to_fp32(fp32_to_bf16_bits(x))


def rms(x, eps, weight=None, centered=False):
    y = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    if weight is None:
        return y
    return y * (1 + weight if centered else weight)


def rope(x, theta):
    half = x.shape[-1] // 2
    freqs = np.float64(theta) ** (-np.arange(half, dtype=np.float64) / np.float64(half))
    angles = np.arange(len(x), dtype=np.float64)[:, None, None] * freqs
    c = np.cos(angles).astype(np.float32)
    s = np.sin(angles).astype(np.float32)
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate((a * c - b * s, b * c + a * s), axis=-1)


def attention(q, k, v, window=None):
    """Causal GQA on [tokens, heads, dim], bounded to one query at a time."""
    m, heads, d = q.shape
    kv_heads = k.shape[1]
    out = np.empty_like(q)
    for t in range(m):
        start = max(0, t + 1 - window) if window else 0
        keys = k[start : t + 1].transpose(1, 2, 0)
        values = v[start : t + 1].transpose(1, 0, 2)
        scores = (q[t].reshape(kv_heads, -1, d) @ keys) * (d**-0.5)
        prob = np.exp(scores - scores.max(-1, keepdims=True))
        prob /= prob.sum(-1, keepdims=True)
        out[t] = (prob @ values).reshape(heads, d)
    return out.reshape(m, -1)


def load_kernel(path):
    try:
        fn = ctypes.CDLL(str(path.resolve())).muse_project_v2
    except AttributeError as exc:
        raise ValueError("rebuild muse-reference for the v2 projection API") from exc
    fn.restype = None
    fn.argtypes = [ctypes.c_int] * 4 + [
        np.ctypeslib.ndpointer(dtype=t, flags=("C_CONTIGUOUS", "ALIGNED"))
        for t in ("u1", "f4", "f4", "i1", "f4", "i4", "f4")
    ]
    return fn


def projection(packed, scale, offset, x, mode="grouped", kernel=None):
    if mode not in KERNEL_MODES:
        raise ValueError("only grouped arithmetic mode is supported")
    a, sx = activation(x)
    m, k = a.shape
    n = packed.shape[0]
    if (
        packed.shape != (n, k // 2)
        or packed.dtype != np.uint8
        or max(n * k, m * k, m * n) >= 2**31
    ):
        raise ValueError("invalid projection dimensions")
    for meta in (scale, offset):
        if (
            meta.shape != (n, k // 256)
            or meta.dtype != np.float16
            or not np.isfinite(meta).all()
        ):
            raise ValueError("invalid group metadata")
    if kernel is None:
        return project(interleave(packed), scale, offset, x)
    out = np.empty((m, n), "f4")
    kernel(
        m,
        n,
        k,
        KERNEL_MODES[mode],
        packed,
        scale.astype("f4"),
        offset.astype("f4"),
        a,
        sx.astype("f4"),
        group_sums(a),
        out,
    )
    return out


def cache_values(x, local, kv_mode):
    if kv_mode not in ("meta", "fp16", "q4"):
        raise ValueError("unknown KV mode")
    if not local and kv_mode != "fp16":
        return dequantize(*quantize(x))
    if kv_mode == "meta":
        return bf16(x)
    return x.astype("f2").astype("f4")


class Graph:
    def __init__(self, source, mode, kernel=None, kv_mode="meta"):
        self.kv_mode = kv_mode
        self.source = source
        self.mode = mode
        self.kernel = kernel
        self.trace = {}

    def weights(self, name, first, count):
        return tuple(
            self.source.rows(name + ".weight_" + key, first, count)
            for key in ("packed", "scale", "offset")
        )

    def linear(self, name, x):
        rows = self.source.entries[name + ".weight_packed"][-1][0]
        out = np.empty((len(x), rows), "f4")
        step = 4096 if self.kernel else 256
        for start in range(0, rows, step):
            end = min(start + step, rows)
            out[:, start:end] = projection(
                *self.weights(name, start, end - start), x, self.mode, self.kernel
            )
        return out

    def norm(self, name, x, eps, centered=True):
        weight = self.source.rows(name + ".weight", 0, x.shape[-1])
        return rms(x, eps, bf16_bits_to_fp32(weight), centered)

    def block(self, i, x):
        base = f"{BASE}layers.{i}."
        att = base + "self_attn."
        mlp = base + "mlp."
        z = self.norm(base + "input_layernorm", x, 1e-5)
        q = rms(self.linear(att + "q_proj", z).reshape(-1, 32, 128), 1e-5) * 3.87
        k = rms(self.linear(att + "k_proj", z).reshape(-1, 2, 128), 1e-5)
        v = self.linear(att + "v_proj", z).reshape(-1, 2, 128)
        gate = self.linear(att + "gate_proj", z)
        local = i % 4 != 3
        if local:
            q, k = rope(q, 500000.0), rope(k, 500000.0)
        k = cache_values(k, local, self.kv_mode)
        v = cache_values(v, local, self.kv_mode)
        gated = attention(q, k, v, 2048 if local else None) * sigmoid(gate)
        o = self.linear(att + "o_proj", gated)
        residual = x + self.norm(base + "post_attention_layernorm", o, 1e-8)
        z = self.norm(base + "pre_feedforward_layernorm", residual, 1e-5)
        gate = self.linear(mlp + "gate_proj", z)
        hidden = gate * sigmoid(gate) * self.linear(mlp + "up_proj", z)
        ffn = self.linear(mlp + "down_proj", hidden)
        y = residual + self.norm(base + "post_feedforward_layernorm", ffn, 1e-8)
        if i in TRACE:
            for key, value in (
                ("q", q),
                ("k", k),
                ("v", v),
                ("gated", gated),
                ("residual", residual),
                ("swiglu", hidden),
                ("ffn", ffn),
                ("x", y),
            ):
                self.trace[f"blk.{i}.{key}"] = value
        return y

    def embedding(self, ids):
        emb = [
            decode_bf16(*self.weights(BASE + "embed_tokens", int(t), 1)) for t in ids
        ]
        return bf16_bits_to_fp32(np.concatenate(emb))

    def forward(self, ids):
        x = rms(self.embedding(ids), 1e-5)
        for i in range(52):
            x = self.block(i, x)
            print(self.mode, "block", i, flush=True)
        x = self.norm(BASE + "norm", x, 1e-5, centered=False)
        self.trace["final_norm"] = x
        logits = self.linear("lm_head", x)
        return 20 * np.tanh(logits * 0.19611613513818404 / 20)


def sigmoid(x):
    return np.exp(-np.logaddexp(0, -x))


def fixture(folder, ids, mode, trace, logits, kv_mode="meta"):
    if logits.shape != (len(ids), 202048) or not np.isfinite(logits).all():
        raise ValueError("invalid logits")
    source = trace_source()
    np.savez(
        folder / "blocks.npz",
        ids=ids,
        source=source,
        revision=REVISION,
        mode=mode + ("-a8-swaBF16-globalQ4" if kv_mode == "meta" else f"-kv-{kv_mode}"),
        **trace,
    )
    for start in range(0, len(ids), SHARD_ROWS):
        rows = logits[start : start + SHARD_ROWS]
        labels = ids[start + 1 : start + len(rows) + 1]
        x = rows[: len(labels)].astype("f8")
        loss = np.logaddexp.reduce(x, axis=1) - x[np.arange(len(labels)), labels]
        np.savez(folder / f"head-{start // SHARD_ROWS}.npz", logits=rows, nll=loss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--kernel", type=Path)
    parser.add_argument("--kv-mode", choices=("meta", "q4", "fp16"), default="meta")
    parser.add_argument(
        "--modes", nargs="+", choices=tuple(KERNEL_MODES), default=MODES
    )
    parser.add_argument("--ids", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if not 2 <= len(args.ids) <= 256 or not all(0 <= t < 202048 for t in args.ids):
        parser.error("expected 2 to 256 vocabulary IDs")
    if len(set(args.modes)) != len(args.modes):
        parser.error("duplicate mode")
    if args.output.exists():
        parser.error("choose a new output directory")
    kernel = load_kernel(args.kernel) if args.kernel else None
    ids = np.array(args.ids, "i4")
    source = Checkpoint(args.root)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        folder = Path(tmp) / "fixtures"
        for mode in args.modes:
            graph = Graph(source, mode, kernel, args.kv_mode)
            logits = graph.forward(ids)
            (folder / mode).mkdir(parents=True)
            fixture(folder / mode, ids, mode, graph.trace, logits, args.kv_mode)
        folder.rename(args.output)


if __name__ == "__main__":
    main()
