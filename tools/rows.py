"""Reversible row mappings for merging target W4 weight matrices.

Maps Q/K/V/gate into 8704 rows and FFN gate/up into 39936 rows (split regions
or interleaved pairs), applying the exact same permutation to packed bytes,
FP16 scales, and FP16 offsets while preserving intra-branch row order (so Q/K
half-split layout is untouched) and keeping embedding separate from lm_head.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

LAYERS = 52
HIDDEN = 6656
FFN = 19968
VOCAB = 202048
HEAD_DIM = 128
Q_HEADS = 32
KV_HEADS = 2
Q_ROWS = Q_HEADS * HEAD_DIM  # 4096
KV_ROWS = KV_HEADS * HEAD_DIM  # 256
QKVG_ROWS = Q_ROWS + KV_ROWS + KV_ROWS + Q_ROWS  # 8704
FFN_PAIR_ROWS = FFN * 2  # 39936
GROUP_SIZE = 256

QKVG_ORDER = ("q", "k", "v", "gate")
FFN_ORDER = ("gate", "up")
FFN_VARIANTS = ("split", "paired")
LAYER_KEYS = ("q", "k", "v", "gate", "o", "ffn_gate", "ffn_up", "down")
MERGED_LAYER_KEYS = ("qkvg", "o", "gate_up", "down")


def _positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _check_keys(mapping, expected, label):
    keys = set(mapping.keys())
    want = set(expected)
    if keys != want:
        missing = sorted(want - keys)
        extra = sorted(keys - want)
        raise ValueError(f"{label} keys mismatch: missing={missing}, extra={extra}")


@dataclass(frozen=True)
class QuantMatrix:
    """One quantized matrix triple sharing leading row dimension N."""

    packed: np.ndarray
    scale: np.ndarray
    offset: np.ndarray

    def __post_init__(self):
        if (
            not isinstance(self.packed, np.ndarray)
            or self.packed.ndim != 2
            or self.packed.dtype != np.uint8
            or self.packed.shape[0] == 0
            or self.packed.shape[1] == 0
            or self.packed.shape[1] % (GROUP_SIZE // 2)
        ):
            raise ValueError(
                "packed must be uint8 [N, K/2] with N > 0 and K divisible by 256"
            )
        n, half_k = self.packed.shape
        groups = half_k // (GROUP_SIZE // 2)
        for name, meta in (("scale", self.scale), ("offset", self.offset)):
            if (
                not isinstance(meta, np.ndarray)
                or meta.dtype != np.float16
                or meta.shape != (n, groups)
            ):
                raise ValueError(f"{name} must be float16 [{n}, {groups}]")

    @property
    def rows(self):
        return int(self.packed.shape[0])

    @property
    def k(self):
        return int(self.packed.shape[1] * 2)

    @property
    def groups(self):
        return int(self.scale.shape[1])

    def copy(self):
        return QuantMatrix(self.packed.copy(), self.scale.copy(), self.offset.copy())


@dataclass(frozen=True)
class RowMap:
    """Bijective row permutation from named source matrices to one merged matrix."""

    layout: str
    variant: str
    sources: tuple[tuple[str, int], ...]
    total_rows: int
    dst_indices: Mapping[str, np.ndarray]

    def __post_init__(self):
        if not self.sources:
            raise ValueError("sources must be non-empty")
        seen_names = set()
        expected_total = 0
        for name, count in self.sources:
            if name in seen_names:
                raise ValueError(f"duplicate source name {name!r}")
            seen_names.add(name)
            expected_total += _positive_int(f"rows for {name!r}", count)
        if self.total_rows != expected_total:
            raise ValueError(f"total_rows={self.total_rows} != sum={expected_total}")
        _check_keys(self.dst_indices, seen_names, "dst_indices")

        seen = np.zeros(self.total_rows, dtype=bool)
        frozen = {}
        for name, count in self.sources:
            raw = self.dst_indices[name]
            if (
                not isinstance(raw, np.ndarray)
                or raw.ndim != 1
                or raw.dtype.kind not in ("i", "u")
                or raw.shape[0] != count
            ):
                raise ValueError(f"dst_indices[{name!r}] must be 1D int[{count}]")
            idx = np.array(raw, dtype=np.int64, copy=True)
            if idx.min() < 0 or idx.max() >= self.total_rows:
                raise ValueError(
                    f"dst_indices[{name!r}] out of range [0, {self.total_rows})"
                )
            if seen[idx].any():
                raise ValueError(f"dst_indices[{name!r}] collides with another row")
            seen[idx] = True
            frozen[name] = np.frombuffer(idx.tobytes(), dtype=np.int64)
        if not seen.all():
            raise ValueError("dst_indices does not cover every merged row")
        object.__setattr__(self, "dst_indices", MappingProxyType(frozen))

    def inverse(self):
        """Return (branch_id, src_row) int32 arrays indexed by merged destination row."""
        branch_id = np.empty(self.total_rows, dtype=np.int32)
        src_row = np.empty(self.total_rows, dtype=np.int32)
        for bid, (name, count) in enumerate(self.sources):
            idx = self.dst_indices[name]
            branch_id[idx] = bid
            src_row[idx] = np.arange(count, dtype=np.int32)
        return branch_id, src_row


def qkvg_map(q_rows=Q_ROWS, kv_rows=KV_ROWS, variant="split"):
    """Build Q/K/V/gate -> merged row mapping preserving intra-branch order."""
    if variant != "split":
        raise ValueError(f"unsupported qkvg variant {variant!r}; expected 'split'")
    q_rows = _positive_int("q_rows", q_rows)
    kv_rows = _positive_int("kv_rows", kv_rows)
    sources = (("q", q_rows), ("k", kv_rows), ("v", kv_rows), ("gate", q_rows))
    dst_indices = {}
    offset = 0
    for name, count in sources:
        dst_indices[name] = np.arange(offset, offset + count, dtype=np.int64)
        offset += count
    return RowMap("qkvg", variant, sources, offset, dst_indices)


def ffn_map(variant="split", ffn_rows=FFN):
    """Build gate/up -> merged row mapping for 'split' regions or 'paired' rows."""
    if variant not in FFN_VARIANTS:
        raise ValueError(
            f"unsupported ffn variant {variant!r}; expected one of {FFN_VARIANTS}"
        )
    ffn_rows = _positive_int("ffn_rows", ffn_rows)
    total = ffn_rows * 2
    if variant == "split":
        gate_idx = np.arange(0, ffn_rows, dtype=np.int64)
        up_idx = np.arange(ffn_rows, total, dtype=np.int64)
    else:
        gate_idx = np.arange(0, total, 2, dtype=np.int64)
        up_idx = np.arange(1, total, 2, dtype=np.int64)
    sources = (("gate", ffn_rows), ("up", ffn_rows))
    return RowMap("ffn", variant, sources, total, {"gate": gate_idx, "up": up_idx})


def merge_array(parts, mapping):
    """Merge 2D arrays along axis 0 via raw byte copy."""
    if not isinstance(parts, Mapping):
        raise TypeError("parts must be a mapping")
    _check_keys(parts, (name for name, _ in mapping.sources), "parts")
    first_name = mapping.sources[0][0]
    first = parts[first_name]
    if not isinstance(first, np.ndarray) or first.ndim != 2:
        raise ValueError(f"parts[{first_name!r}] must be a 2D ndarray")
    dtype = first.dtype
    cols = first.shape[1]
    out_bytes = np.empty((mapping.total_rows, cols * dtype.itemsize), dtype=np.uint8)
    for name, count in mapping.sources:
        arr = parts[name]
        if not isinstance(arr, np.ndarray) or arr.ndim != 2:
            raise ValueError(f"parts[{name!r}] must be a 2D ndarray")
        if arr.dtype != dtype or arr.shape != (count, cols):
            raise ValueError(
                f"parts[{name!r}] expected ({count}, {cols}) {dtype}, got {arr.shape} {arr.dtype}"
            )
        src_bytes = (
            np.ascontiguousarray(arr)
            .view(np.uint8)
            .reshape(count, cols * dtype.itemsize)
        )
        out_bytes[mapping.dst_indices[name]] = src_bytes
    return out_bytes.view(dtype).reshape(mapping.total_rows, cols)


def split_array(merged, mapping):
    """Invert merge_array along axis 0 via raw byte copy."""
    if not isinstance(merged, np.ndarray) or merged.ndim != 2:
        raise ValueError("merged must be a 2D ndarray")
    if merged.shape[0] != mapping.total_rows:
        raise ValueError(
            f"merged expected {mapping.total_rows} rows, got {merged.shape[0]}"
        )
    dtype = merged.dtype
    cols = merged.shape[1]
    raw = (
        np.ascontiguousarray(merged)
        .view(np.uint8)
        .reshape(mapping.total_rows, cols * dtype.itemsize)
    )
    parts = {}
    for name, count in mapping.sources:
        idx = mapping.dst_indices[name]
        part = np.take(raw, idx, axis=0)
        parts[name] = part.view(dtype).reshape(count, cols)
    return parts


def merge_matrix(parts, mapping):
    """Apply the same RowMap to packed, scale, and offset tensors."""
    if not isinstance(parts, Mapping):
        raise TypeError("parts must be a mapping")
    _check_keys(parts, (name for name, _ in mapping.sources), "parts")
    for name, mat in parts.items():
        if not isinstance(mat, QuantMatrix):
            raise TypeError(f"parts[{name!r}] must be a QuantMatrix")
    packed = merge_array({name: mat.packed for name, mat in parts.items()}, mapping)
    scale = merge_array({name: mat.scale for name, mat in parts.items()}, mapping)
    offset = merge_array({name: mat.offset for name, mat in parts.items()}, mapping)
    return QuantMatrix(packed, scale, offset)


def split_matrix(merged, mapping):
    """Invert merge_matrix back to source QuantMatrix triples."""
    if not isinstance(merged, QuantMatrix):
        raise TypeError("merged must be a QuantMatrix")
    packed = split_array(merged.packed, mapping)
    scale = split_array(merged.scale, mapping)
    offset = split_array(merged.offset, mapping)
    return {
        name: QuantMatrix(packed[name], scale[name], offset[name])
        for name, _ in mapping.sources
    }


def validate_embedding_pair(embed, lm_head, vocab=VOCAB, hidden=HIDDEN):
    """Ensure embedding and lm_head have target shapes and share no buffers."""
    if not isinstance(embed, QuantMatrix) or not isinstance(lm_head, QuantMatrix):
        raise TypeError("embed and lm_head must be QuantMatrix instances")
    vocab = _positive_int("vocab", vocab)
    hidden = _positive_int("hidden", hidden)
    if hidden % GROUP_SIZE:
        raise ValueError(f"hidden={hidden} must be divisible by {GROUP_SIZE}")
    for name, mat in (("embed", embed), ("lm_head", lm_head)):
        if (mat.rows, mat.k) != (vocab, hidden):
            raise ValueError(
                f"{name} expected ({vocab}, {hidden}), got ({mat.rows}, {mat.k})"
            )
    for field in ("packed", "scale", "offset"):
        if np.shares_memory(getattr(embed, field), getattr(lm_head, field)):
            raise ValueError(f"embed and lm_head must not share {field} memory")


def _check_layer_dims(hidden, q_rows, kv_rows, ffn_rows):
    for label, val in (("hidden", hidden), ("q_rows", q_rows), ("ffn_rows", ffn_rows)):
        if val % GROUP_SIZE:
            raise ValueError(f"{label}={val} must be divisible by {GROUP_SIZE}")
    _positive_int("kv_rows", kv_rows)


def merge_layer(
    layer, ffn_variant="split", q_rows=Q_ROWS, kv_rows=KV_ROWS, ffn_rows=FFN
):
    """Merge one transformer block's Q/K/V/gate and FFN gate/up matrices."""
    if not isinstance(layer, Mapping):
        raise TypeError("layer must be a mapping")
    _check_keys(layer, LAYER_KEYS, "layer")
    for name, mat in layer.items():
        if not isinstance(mat, QuantMatrix):
            raise TypeError(f"layer[{name!r}] must be a QuantMatrix")
    hidden = layer["q"].k
    _check_layer_dims(hidden, q_rows, kv_rows, ffn_rows)
    expected = {
        "q": (q_rows, hidden),
        "k": (kv_rows, hidden),
        "v": (kv_rows, hidden),
        "gate": (q_rows, hidden),
        "o": (hidden, q_rows),
        "ffn_gate": (ffn_rows, hidden),
        "ffn_up": (ffn_rows, hidden),
        "down": (hidden, ffn_rows),
    }
    for name, want in expected.items():
        got = (layer[name].rows, layer[name].k)
        if got != want:
            raise ValueError(f"layer[{name!r}] expected {want}, got {got}")

    qkvg = merge_matrix(
        {name: layer[name] for name in QKVG_ORDER},
        qkvg_map(q_rows=q_rows, kv_rows=kv_rows),
    )
    gate_up = merge_matrix(
        {"gate": layer["ffn_gate"], "up": layer["ffn_up"]},
        ffn_map(variant=ffn_variant, ffn_rows=ffn_rows),
    )
    return {
        "qkvg": qkvg,
        "o": layer["o"].copy(),
        "gate_up": gate_up,
        "down": layer["down"].copy(),
    }


def split_layer(
    merged, ffn_variant="split", q_rows=Q_ROWS, kv_rows=KV_ROWS, ffn_rows=FFN
):
    """Invert merge_layer back to the 8 source QuantMatrix triples."""
    if not isinstance(merged, Mapping):
        raise TypeError("merged must be a mapping")
    _check_keys(merged, MERGED_LAYER_KEYS, "merged layer")
    for name, mat in merged.items():
        if not isinstance(mat, QuantMatrix):
            raise TypeError(f"merged[{name!r}] must be a QuantMatrix")
    hidden = merged["qkvg"].k
    _check_layer_dims(hidden, q_rows, kv_rows, ffn_rows)
    qkvg_rows = 2 * q_rows + 2 * kv_rows
    expected = {
        "qkvg": (qkvg_rows, hidden),
        "o": (hidden, q_rows),
        "gate_up": (2 * ffn_rows, hidden),
        "down": (hidden, ffn_rows),
    }
    for name, want in expected.items():
        got = (merged[name].rows, merged[name].k)
        if got != want:
            raise ValueError(f"merged[{name!r}] expected {want}, got {got}")

    qkvg_parts = split_matrix(merged["qkvg"], qkvg_map(q_rows=q_rows, kv_rows=kv_rows))
    ffn_parts = split_matrix(
        merged["gate_up"], ffn_map(variant=ffn_variant, ffn_rows=ffn_rows)
    )
    return {
        "q": qkvg_parts["q"],
        "k": qkvg_parts["k"],
        "v": qkvg_parts["v"],
        "gate": qkvg_parts["gate"],
        "o": merged["o"].copy(),
        "ffn_gate": ffn_parts["gate"],
        "ffn_up": ffn_parts["up"],
        "down": merged["down"].copy(),
    }
