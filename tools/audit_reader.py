"""Audit P1-01 streaming row reads and P1-04 W4A8 projections on a local target."""

import argparse
import json
import math
import mmap
import struct
import time
from pathlib import Path

import numpy as np

from .checkpoint import REVISION, SHARDS, Checkpoint, schema
from .decode import decode_fp64, unpack_codes
from .quant import activation, deinterleave, group_dots, group_sums, interleave, project

DTYPE_ITEMSIZE = {"U8": 1, "F16": 2, "BF16": 2}
NP_DTYPES = {"U8": np.dtype("u1"), "F16": np.dtype("<f2"), "BF16": np.dtype("<u2")}
PROJECTION_SHAPES = (
    ("lm_head", 202048, 6656),
    ("model.language_model.layers.0.self_attn.q_proj", 4096, 6656),
    ("model.language_model.layers.0.self_attn.k_proj", 256, 6656),
    ("model.language_model.layers.0.self_attn.o_proj", 6656, 4096),
    ("model.language_model.layers.0.mlp.gate_proj", 19968, 6656),
    ("model.language_model.layers.0.mlp.down_proj", 6656, 19968),
)


def _unique_object_pairs(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError(f"duplicate JSON key in safetensors header: {key}")
        seen[key] = value
    return seen


def _has_module(name):
    try:
        __import__(name)
        return True
    except ImportError:
        return False


class _MmapSafetensors:
    """Independent minimal mmap-based safetensors reader for raw byte verification."""

    def __init__(self, path):
        self.path = path
        self._file = path.open("rb")
        self._size = path.stat().st_size
        if self._size < 8:
            self._file.close()
            raise ValueError(f"truncated safetensors file: {path.name}")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            header_len = struct.unpack_from("<Q", self._mm, 0)[0]
            data_start = 8 + header_len
            if header_len == 0 or data_start > self._size:
                raise ValueError(f"invalid header length in {path.name}: {header_len}")
            raw = self._mm[8:data_start]
            parsed = json.loads(
                raw.decode("utf-8"), object_pairs_hook=_unique_object_pairs
            )
            parsed.pop("__metadata__", None)
            self._data_start = data_start
            self.tensors = {}
            spans = []
            for name, meta in parsed.items():
                dtype = meta["dtype"]
                shape = meta["shape"]
                start, end = meta["data_offsets"]
                if dtype not in DTYPE_ITEMSIZE:
                    raise ValueError(f"unsupported dtype {dtype} for {name}")
                if not isinstance(shape, list) or any(
                    type(d) is not int or d < 0 for d in shape
                ):
                    raise ValueError(f"invalid shape for {name}: {shape}")
                if (
                    type(start) is not int
                    or type(end) is not int
                    or start < 0
                    or end < start
                ):
                    raise ValueError(f"invalid offsets for {name}: {[start, end]}")
                expected_bytes = math.prod(shape) * DTYPE_ITEMSIZE[dtype]
                if end - start != expected_bytes:
                    raise ValueError(
                        f"byte length mismatch for {name}: got {end - start}, expected {expected_bytes}"
                    )
                if data_start + end > self._size:
                    raise ValueError(f"tensor {name} exceeds file size")
                self.tensors[name] = (dtype, shape, start, end)
                spans.append((start, end, name))
            spans.sort()
            cursor = 0
            for start, end, name in spans:
                if start != cursor:
                    raise ValueError(
                        f"non-contiguous offset in {path.name} at {name}: {start} != {cursor}"
                    )
                cursor = end
            if data_start + cursor != self._size:
                raise ValueError(f"trailing bytes in {path.name}")
            self.first_tensor = spans[0][2]
            self.last_tensor = spans[-1][2]
        except Exception:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_file", None) is not None:
            self._file.close()
            self._file = None

    def read_rows_raw(self, name, first, count):
        dtype, shape, start, _ = self.tensors[name]
        if first < 0 or count < 1 or first + count > shape[0]:
            raise ValueError(
                f"row range out of bounds for {name}: {first}+{count} > {shape[0]}"
            )
        stride = math.prod(shape[1:]) * DTYPE_ITEMSIZE[dtype]
        offset = self._data_start + start + first * stride
        return self._mm[offset : offset + count * stride]

    def shard_head_bytes(self, count):
        return self._mm[self._data_start : self._data_start + count]

    def shard_tail_bytes(self, count):
        return self._mm[self._size - count : self._size]


def _check_slice(
    source, name, first, expected_dtype, expected_shape, ref_bytes, ref_label
):
    actual = source.rows(name, first, 1)
    want_shape = (1, *expected_shape[1:])
    if actual.dtype != expected_dtype:
        raise ValueError(f"{name}@{first}: dtype {actual.dtype} != {expected_dtype}")
    if actual.shape != want_shape:
        raise ValueError(f"{name}@{first}: shape {actual.shape} != {want_shape}")
    if actual.tobytes() != ref_bytes:
        raise ValueError(f"{name}@{first}: raw bytes mismatch vs {ref_label}")


def audit_p101(root, source):
    expected_schema = schema()
    if source.entries.keys() != expected_schema.keys():
        raise ValueError("Checkpoint entries do not match target schema")

    has_safetensors = _has_module("safetensors")
    has_ml_dtypes = _has_module("ml_dtypes")
    safe_open = __import__("safetensors").safe_open if has_safetensors else None

    counts = {"U8": 0, "F16": 0, "BF16": 0}
    checked_slices = 0
    seen_names = set()
    used_backends = set()

    for shard in SHARDS:
        path = root / shard
        shard_expected = {
            name: entry for name, entry in source.entries.items() if entry[0] == path
        }
        if not shard_expected:
            raise ValueError(f"no tensors mapped to {shard}")

        with _MmapSafetensors(path) as mm_reader:
            if mm_reader.tensors.keys() != shard_expected.keys():
                raise ValueError(f"{shard}: mmap tensor names mismatch")

            st_ctx = safe_open(path, framework="np") if safe_open is not None else None
            try:
                if st_ctx is not None and set(st_ctx.keys()) != shard_expected.keys():
                    raise ValueError(f"{shard}: safetensors tensor names mismatch")

                for name in sorted(shard_expected):
                    _, start, kind, shape = shard_expected[name]
                    mm_kind, mm_shape, mm_start, _ = mm_reader.tensors[name]
                    if (kind, shape) != (mm_kind, mm_shape):
                        raise ValueError(f"{name}: schema mismatch vs mmap header")
                    if start != mm_reader._data_start + mm_start:
                        raise ValueError(
                            f"{name}: payload offset mismatch vs mmap header"
                        )
                    if name in seen_names:
                        raise ValueError(f"duplicate tensor across shards: {name}")
                    seen_names.add(name)
                    counts[kind] += 1

                    row_bytes = math.prod(shape[1:]) * DTYPE_ITEMSIZE[kind]
                    np_dtype = NP_DTYPES[kind]
                    first_idx, last_idx = 0, shape[0] - 1

                    if st_ctx is not None:
                        sl = st_ctx.get_slice(name)
                        if sl.get_dtype() != kind or sl.get_shape() != shape:
                            raise ValueError(f"{name}: safetensors metadata mismatch")

                    use_st = st_ctx is not None and (kind != "BF16" or has_ml_dtypes)
                    if use_st:
                        ref_label = "safetensors(np)"
                        used_backends.add(ref_label)
                        first_arr = np.asarray(sl[first_idx : first_idx + 1])
                        last_arr = np.asarray(sl[last_idx : last_idx + 1])
                        if kind == "BF16":
                            first_bytes = (
                                first_arr.view(np.uint16)
                                .astype("<u2", copy=False)
                                .tobytes()
                            )
                            last_bytes = (
                                last_arr.view(np.uint16)
                                .astype("<u2", copy=False)
                                .tobytes()
                            )
                        else:
                            first_bytes = first_arr.astype(
                                np_dtype, copy=False
                            ).tobytes()
                            last_bytes = last_arr.astype(np_dtype, copy=False).tobytes()
                    else:
                        ref_label = "mmap"
                        used_backends.add(ref_label)
                        first_bytes = mm_reader.read_rows_raw(name, first_idx, 1)
                        last_bytes = mm_reader.read_rows_raw(name, last_idx, 1)

                    _check_slice(
                        source, name, first_idx, np_dtype, shape, first_bytes, ref_label
                    )
                    _check_slice(
                        source, name, last_idx, np_dtype, shape, last_bytes, ref_label
                    )
                    checked_slices += 2

                    if name == mm_reader.first_tensor:
                        head_bytes = mm_reader.shard_head_bytes(row_bytes)
                        _check_slice(
                            source,
                            name,
                            0,
                            np_dtype,
                            shape,
                            head_bytes,
                            f"{shard}:head",
                        )
                    if name == mm_reader.last_tensor:
                        tail_bytes = mm_reader.shard_tail_bytes(row_bytes)
                        _check_slice(
                            source,
                            name,
                            last_idx,
                            np_dtype,
                            shape,
                            tail_bytes,
                            f"{shard}:tail",
                        )
            finally:
                if st_ctx is not None:
                    st_ctx.__exit__(None, None, None)

        print(
            f"P1-01 {shard}: tensors={len(shard_expected)} "
            f"first={mm_reader.first_tensor} last={mm_reader.last_tensor} OK",
            flush=True,
        )

    if seen_names != expected_schema.keys():
        raise ValueError("missing or extra tensors after shard scan")
    if (counts["U8"], counts["F16"], counts["BF16"]) != (418, 836, 209):
        raise ValueError(f"unexpected tensor dtype counts: {counts}")

    backends = "+".join(sorted(used_backends))
    print(
        f"P1-01 PASS: revision={REVISION} tensors={len(seen_names)} "
        f"(U8={counts['U8']} F16={counts['F16']} BF16={counts['BF16']}) "
        f"rows_checked={checked_slices} backends={backends}",
        flush=True,
    )


def _reference_dot_sums(a, packed, scale, offset, sx, native):
    """Independent grouped INT32 dot/sum reference decoded from Meta even/odd bytes."""
    m, k = a.shape
    groups = k // 256
    q_meta = unpack_codes(packed).reshape(packed.shape[0], groups, 256)
    a_grouped = a.reshape(m, groups, 256)
    y = np.zeros((m, packed.shape[0]), dtype=np.float32)
    max_abs_dot = 0
    min_sum = 0
    max_sum = 0
    for g, actual_dot in zip(range(groups), group_dots(native, a), strict=True):
        ag_i64 = a_grouped[:, g, :].astype(np.int64)
        qg_i64 = q_meta[:, g, :].astype(np.int64)
        dot_i64 = ag_i64 @ qg_i64.T
        if np.max(np.abs(dot_i64)) > np.iinfo(np.int32).max:
            raise ValueError(f"INT32 dot overflow at group {g}")
        sum_i64 = ag_i64.sum(axis=1, keepdims=True)
        if np.max(np.abs(sum_i64)) > np.iinfo(np.int32).max:
            raise ValueError(f"INT32 sum overflow at group {g}")
        if actual_dot.dtype != np.int32 or not np.array_equal(actual_dot, dot_i64):
            raise ValueError(f"INT32 dot mismatch at group {g}")
        dot_i32 = dot_i64.astype(np.int32)
        sum_i32 = sum_i64.astype(np.int32)
        max_abs_dot = max(max_abs_dot, int(np.max(np.abs(dot_i32))))
        min_sum = min(min_sum, int(np.min(sum_i32)))
        max_sum = max(max_sum, int(np.max(sum_i32)))
        y += (
            dot_i32.astype(np.float32) + sum_i32.astype(np.float32) * offset[:, g]
        ) * scale[:, g]
    return y * sx, max_abs_dot, min_sum, max_sum


def _check_invalid_metadata(native, scale, offset, x):
    """Verify project rejects wrong metadata shape, wrong dtype, and NaN."""
    for bad in (scale[:, :-1], scale.astype(np.float32), np.full_like(scale, np.nan)):
        for args in ((native, bad, offset, x), (native, scale, bad, x)):
            try:
                project(*args)
            except ValueError:
                pass
            else:
                raise ValueError("project accepted invalid metadata")


def audit_p104(source, row_count=4, tol=1e-5, seed=906):
    rng = np.random.default_rng(seed)
    max_rel_l2 = 0.0
    checked_invalid = False

    for prefix, expected_n, expected_k in PROJECTION_SHAPES:
        packed_entry = source.entries[prefix + ".weight_packed"]
        scale_entry = source.entries[prefix + ".weight_scale"]
        offset_entry = source.entries[prefix + ".weight_offset"]
        if packed_entry[3] != [expected_n, expected_k // 2]:
            raise ValueError(f"{prefix}: unexpected packed shape {packed_entry[3]}")
        if scale_entry[3] != [expected_n, expected_k // 256]:
            raise ValueError(f"{prefix}: unexpected scale shape {scale_entry[3]}")
        if offset_entry[3] != [expected_n, expected_k // 256]:
            raise ValueError(f"{prefix}: unexpected offset shape {offset_entry[3]}")

        count = min(row_count, expected_n)
        for label, first in (("first", 0), ("last", expected_n - count)):
            packed = source.rows(prefix + ".weight_packed", first, count)
            scale = source.rows(prefix + ".weight_scale", first, count)
            offset = source.rows(prefix + ".weight_offset", first, count)
            native = interleave(packed)
            np.testing.assert_array_equal(deinterleave(native), packed)

            x = rng.normal(size=(8, expected_k)).astype(np.float32)
            a, sx = activation(x)
            sums = group_sums(a)
            expected_sums = a.reshape(a.shape[0], expected_k // 256, 256).sum(
                axis=2, dtype=np.int64
            )
            if sums.dtype != np.int32 or not np.array_equal(sums, expected_sums):
                raise ValueError(f"{prefix} [{label}]: group_sums mismatch")

            if not checked_invalid:
                _check_invalid_metadata(native, scale, offset, x)
                checked_invalid = True

            actual = project(native, scale, offset, x)
            ref_grouped, max_dot, min_sum, max_sum = _reference_dot_sums(
                a, packed, scale, offset, sx, native
            )
            proj_diff = float(np.max(np.abs(actual - ref_grouped)))
            if not np.allclose(actual, ref_grouped, rtol=1e-6, atol=1e-6):
                raise ValueError(
                    f"{prefix} [{label}]: project vs dot/sum ref max_abs={proj_diff}"
                )

            dense_w = decode_fp64(packed, scale, offset)
            expected_fp64 = (a.astype(np.float64) * sx.astype(np.float64)) @ dense_w.T
            denom = float(np.linalg.norm(expected_fp64))
            rel_l2 = (
                float(np.linalg.norm(actual.astype(np.float64) - expected_fp64)) / denom
            )
            if not math.isfinite(rel_l2) or rel_l2 >= tol:
                raise ValueError(
                    f"{prefix} [{label}]: relative L2 {rel_l2:.6g} >= {tol:.6g}"
                )
            max_rel_l2 = max(max_rel_l2, rel_l2)

            # Verify last-group offset correction identity in FP64.
            last_g = expected_k // 256 - 1
            ag = a[:, last_g * 256 : (last_g + 1) * 256].astype(np.float64)
            qg = unpack_codes(packed)[:, last_g * 256 : (last_g + 1) * 256].astype(
                np.float64
            )
            off_g = offset[:, last_g].astype(np.float64)
            lhs = (ag @ qg.T) + sums[:, last_g : last_g + 1].astype(np.float64) * off_g
            rhs = ag @ (qg + off_g[:, None]).T
            if not np.allclose(lhs, rhs, rtol=1e-12, atol=1e-12):
                raise ValueError(
                    f"{prefix} [{label}]: last-group dot+offset*sum mismatch"
                )

            print(
                f"P1-04 {prefix} [{label}:{first}..{first + count - 1}] "
                f"shape=[{expected_n},{expected_k}] dot_max={max_dot} "
                f"sum=[{min_sum},{max_sum}] proj_diff={proj_diff:.3g} "
                f"rel_l2={rel_l2:.3g}",
                flush=True,
            )

    print(
        f"P1-04 PASS: shapes={len(PROJECTION_SHAPES)} "
        f"slices={len(PROJECTION_SHAPES) * 2} max_rel_l2={max_rel_l2:.3g}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=906)
    args = parser.parse_args()
    if not math.isfinite(args.tol) or args.tol <= 0:
        parser.error("tol must be positive and finite")
    if args.rows < 1:
        raise ValueError("--rows must be >= 1")
    started = time.monotonic()
    source = Checkpoint(args.root)
    audit_p101(args.root, source)
    audit_p104(source, row_count=args.rows, tol=args.tol, seed=args.seed)
    print(f"audit_reader PASS in {time.monotonic() - started:.2f}s", flush=True)


if __name__ == "__main__":
    main()
