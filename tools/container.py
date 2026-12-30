"""Streaming writer and strict validator for the experimental .mi50 container.

Binary layout (all integers little-endian, no native struct dumps):
- Fixed header (HEADER_SIZE bytes):
  magic (8s), version (u32), layout_id (u32), data_align (u32),
  tensor_align (u32), tensor_count (u32), reserved (u32),
  dir_offset (u64), dir_length (u64), data_offset (u64), file_size (u64),
  revision (40s ASCII), dir_sha256 (32s), header_sha256 (32s).
- Directory at HEADER_SIZE: tensor_count entries, each:
  name_len (u16), dtype_code (u8), rank (u8), reserved (u32),
  offset (u64), nbytes (u64), sha256 (32s), name (UTF-8), shape (rank * u64).
- Zero padding up to data_offset (4096-byte aligned).
- Tensor payloads in ascending order, each aligned to 256 bytes with zero padding
  between tensors and no trailing bytes after the final tensor.
"""

import hashlib
import os
import struct
import tempfile
from collections.abc import Mapping
from pathlib import Path

from .checkpoint import REVISION

MAGIC = b"MI50CNT\x00"
VERSION = 1
LAYOUT_ID = 1
LAYOUT_NAME = "ffn-paired+nibble-interleaved+scale-offset-pairs"
DATA_ALIGN = 4096
TENSOR_ALIGN = 256
CHUNK_SIZE = 4 << 20
MAX_DIR_BYTES = 64 << 20

HEADER_STRUCT = struct.Struct("<8sIIIIIIQQQQ40s32s32s")
HEADER_SIZE = HEADER_STRUCT.size
ENTRY_STRUCT = struct.Struct("<HBBIQQ32s")
ENTRY_SIZE = ENTRY_STRUCT.size

U16_MAX = (1 << 16) - 1
U64_MAX = (1 << 64) - 1

DTYPES = {
    "U8": (1, 1),
    "F16": (2, 2),
    "BF16": (3, 2),
}
DTYPE_BY_CODE = {code: (name, itemsize) for name, (code, itemsize) in DTYPES.items()}

REVISION_BYTES = REVISION.encode("ascii")
if len(REVISION_BYTES) != 40:
    raise ValueError("checkpoint revision must be a 40-byte ASCII hash")


def _align_up(value, alignment):
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


def _normalize_specs(specs):
    if not isinstance(specs, Mapping):
        raise TypeError("specs must be a mapping")
    if not specs:
        raise ValueError("specs must be non-empty")
    normalized = []
    for name, spec in specs.items():
        if not isinstance(name, str) or not name or "\x00" in name:
            raise ValueError(f"invalid tensor name: {name!r}")
        name_bytes = name.encode("utf-8")
        if len(name_bytes) > U16_MAX:
            raise ValueError(f"tensor name too long: {name!r}")
        if not isinstance(spec, (tuple, list)) or len(spec) != 2:
            raise ValueError(f"spec for {name!r} must be (dtype, shape)")
        dtype, shape = spec
        if not isinstance(dtype, str) or dtype not in DTYPES:
            raise ValueError(f"unsupported dtype for {name!r}: {dtype!r}")
        if not isinstance(shape, tuple) or not shape or len(shape) > 255:
            raise ValueError(f"shape for {name!r} must be a non-empty tuple")
        nbytes = DTYPES[dtype][1]
        for dim in shape:
            if type(dim) is not int or dim <= 0 or dim > U64_MAX:
                raise ValueError(f"invalid dimension for {name!r}: {dim!r}")
            if nbytes > U64_MAX // dim:
                raise ValueError(f"byte length overflow for {name!r}")
            nbytes *= dim
        code = DTYPES[dtype][0]
        normalized.append((name, name_bytes, dtype, code, shape, nbytes))
    return normalized


def _pack_directory(entries):
    parts = []
    for name_bytes, code, shape, offset, nbytes, digest in entries:
        parts.append(
            ENTRY_STRUCT.pack(
                len(name_bytes), code, len(shape), 0, offset, nbytes, digest
            )
        )
        parts.append(name_bytes)
        parts.append(struct.pack(f"<{len(shape)}Q", *shape))
    return b"".join(parts)


def _pack_header(
    tensor_count, dir_length, data_offset, file_size, dir_sha256, revision=REVISION
):
    rev_bytes = (
        revision.encode("ascii") if isinstance(revision, str) else bytes(revision)
    )
    if len(rev_bytes) != 40:
        raise ValueError("container revision must be a 40-byte ASCII hash")
    prefix = HEADER_STRUCT.pack(
        MAGIC,
        VERSION,
        LAYOUT_ID,
        DATA_ALIGN,
        TENSOR_ALIGN,
        tensor_count,
        0,
        HEADER_SIZE,
        dir_length,
        data_offset,
        file_size,
        rev_bytes,
        dir_sha256,
        b"\x00" * 32,
    )[:-32]
    return prefix + hashlib.sha256(prefix).digest()


def _read_exact(stream, size, label):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError(f"unexpected end of file reading {label}")
    return data


def _check_zero_padding(stream, length, label):
    remaining = length
    while remaining > 0:
        n = min(remaining, CHUNK_SIZE)
        block = _read_exact(stream, n, label)
        if block.count(0) != n:
            raise ValueError(f"non-zero padding in {label}")
        remaining -= n


def _write_zero_padding(stream, length):
    if length <= 0:
        return
    block = bytes(min(length, CHUNK_SIZE))
    remaining = length
    while remaining > 0:
        n = min(remaining, len(block))
        stream.write(block if n == len(block) else block[:n])
        remaining -= n


def write(path, specs, chunks, revision=REVISION):
    """Stream tensors described by ordered specs into path with full integrity metadata.

    specs maps tensor name -> (dtype in {'U8', 'F16', 'BF16'}, tuple shape).
    chunks(name) must yield contiguous bytes or memoryview objects whose combined
    length matches the tensor's exact byte size.
    Returns dict mapping tensor name -> absolute int byte offset.
    """
    if not callable(chunks):
        raise TypeError("chunks must be callable")
    normalized = _normalize_specs(specs)
    dir_length = sum(
        ENTRY_SIZE + len(name_bytes) + len(shape) * 8
        for _, name_bytes, _, _, shape, _ in normalized
    )
    if dir_length > MAX_DIR_BYTES or HEADER_SIZE + dir_length > U64_MAX:
        raise ValueError("directory too large")
    data_offset = _align_up(HEADER_SIZE + dir_length, DATA_ALIGN)
    if data_offset > U64_MAX:
        raise ValueError("data offset overflow")

    planned = []
    offsets = {}
    cursor = data_offset
    for name, name_bytes, dtype, code, shape, nbytes in normalized:
        offset = _align_up(cursor, TENSOR_ALIGN)
        if offset > U64_MAX or offset > U64_MAX - nbytes:
            raise ValueError(f"offset overflow for {name!r}")
        planned.append((name, name_bytes, code, shape, offset, nbytes))
        offsets[name] = offset
        cursor = offset + nbytes
    file_size = cursor

    path = Path(path)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            _write_zero_padding(stream, data_offset)
            entries = []
            prev_end = data_offset
            for name, name_bytes, code, shape, offset, nbytes in planned:
                _write_zero_padding(stream, offset - prev_end)
                hasher = hashlib.sha256()
                written = 0
                for chunk in chunks(name):
                    if isinstance(chunk, bytes):
                        chunk_len = len(chunk)
                        data = chunk
                    elif isinstance(chunk, memoryview):
                        if not chunk.c_contiguous:
                            raise ValueError(f"non-contiguous memoryview for {name!r}")
                        data = chunk if chunk.format == "B" else chunk.cast("B")
                        chunk_len = data.nbytes
                    else:
                        raise TypeError(
                            f"chunk for {name!r} must be bytes or memoryview, got {type(chunk).__name__}"
                        )
                    if chunk_len == 0:
                        continue
                    if chunk_len > nbytes - written:
                        raise ValueError(f"too many bytes for {name!r}")
                    hasher.update(data)
                    stream.write(data)
                    written += chunk_len
                if written != nbytes:
                    raise ValueError(
                        f"wrong byte length for {name!r}: expected {nbytes}, got {written}"
                    )
                entries.append(
                    (name_bytes, code, shape, offset, nbytes, hasher.digest())
                )
                prev_end = offset + nbytes

            if prev_end != file_size:
                raise ValueError("internal file size mismatch")
            dir_bytes = _pack_directory(entries)
            if len(dir_bytes) != dir_length:
                raise ValueError("internal directory length mismatch")
            header_bytes = _pack_header(
                len(entries),
                dir_length,
                data_offset,
                file_size,
                hashlib.sha256(dir_bytes).digest(),
                revision=revision,
            )
            stream.seek(0)
            stream.write(header_bytes)
            stream.write(dir_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return offsets


def _parse_directory(dir_bytes, tensor_count, data_offset, file_size):
    cursor = 0
    total = len(dir_bytes)
    entries = {}
    for _ in range(tensor_count):
        if cursor + ENTRY_SIZE > total:
            raise ValueError("truncated directory entry")
        name_len, code, rank, reserved, offset, nbytes, digest = (
            ENTRY_STRUCT.unpack_from(dir_bytes, cursor)
        )
        cursor += ENTRY_SIZE
        if reserved != 0:
            raise ValueError("non-zero reserved directory field")
        if name_len == 0:
            raise ValueError("empty tensor name in directory")
        if code not in DTYPE_BY_CODE:
            raise ValueError(f"unknown dtype code: {code}")
        dtype, itemsize = DTYPE_BY_CODE[code]
        if rank == 0:
            raise ValueError("zero-rank tensor in directory")
        shape_bytes = rank * 8
        if cursor + name_len + shape_bytes > total:
            raise ValueError("truncated directory entry payload")
        raw_name = dir_bytes[cursor : cursor + name_len]
        cursor += name_len
        try:
            name = raw_name.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("invalid UTF-8 tensor name") from exc
        if "\x00" in name:
            raise ValueError("NUL byte in tensor name")
        if name in entries:
            raise ValueError(f"duplicate tensor name in directory: {name!r}")
        shape = struct.unpack_from(f"<{rank}Q", dir_bytes, cursor)
        cursor += shape_bytes
        expected_nbytes = itemsize
        for dim in shape:
            if dim == 0:
                raise ValueError(f"zero dimension for {name!r}")
            if expected_nbytes > U64_MAX // dim:
                raise ValueError(f"shape byte length overflow for {name!r}")
            expected_nbytes *= dim
        if nbytes != expected_nbytes:
            raise ValueError(
                f"byte length mismatch for {name!r}: expected {expected_nbytes}, got {nbytes}"
            )
        if offset > U64_MAX - nbytes:
            raise ValueError(f"offset overflow for {name!r}")
        if offset < data_offset:
            raise ValueError(f"tensor offset before data region: {name!r}")
        if offset % TENSOR_ALIGN != 0:
            raise ValueError(f"misaligned tensor offset: {name!r}")
        if offset + nbytes > file_size:
            raise ValueError(f"tensor exceeds file size: {name!r}")
        entries[name] = (dtype, shape, offset, nbytes, digest)
    if cursor != total:
        raise ValueError("trailing bytes in directory")
    return entries


def open_container(path, specs, revision=REVISION):
    """Fully validate a .mi50 container and return name -> absolute int byte offset."""
    rev_bytes = (
        revision.encode("ascii") if isinstance(revision, str) else bytes(revision)
    )
    if len(rev_bytes) != 40:
        raise ValueError("container revision must be a 40-byte ASCII hash")
    normalized = _normalize_specs(specs)
    expected = {
        name: (dtype, shape, nbytes) for name, _, dtype, _, shape, nbytes in normalized
    }

    path = Path(path)
    with path.open("rb") as stream:
        actual_size = os.fstat(stream.fileno()).st_size
        if actual_size < HEADER_SIZE:
            raise ValueError("file shorter than header")
        header_bytes = _read_exact(stream, HEADER_SIZE, "header")
        (
            magic,
            version,
            layout_id,
            data_align,
            tensor_align,
            tensor_count,
            reserved,
            dir_offset,
            dir_length,
            data_offset,
            file_size,
            revision_hdr,
            dir_sha256,
            header_sha256,
        ) = HEADER_STRUCT.unpack(header_bytes)

        if magic != MAGIC:
            raise ValueError("invalid magic")
        if version != VERSION:
            raise ValueError(f"unsupported version: {version}")
        if layout_id != LAYOUT_ID:
            raise ValueError(f"unsupported layout ID: {layout_id}")
        if data_align != DATA_ALIGN or tensor_align != TENSOR_ALIGN:
            raise ValueError("unsupported alignment")
        if reserved != 0:
            raise ValueError("non-zero reserved header field")
        if revision_hdr != rev_bytes:
            raise ValueError("unexpected revision")
        if hashlib.sha256(header_bytes[:-32]).digest() != header_sha256:
            raise ValueError("header checksum mismatch")
        if dir_offset != HEADER_SIZE:
            raise ValueError("invalid directory offset")
        if dir_length > MAX_DIR_BYTES or dir_length > actual_size - HEADER_SIZE:
            raise ValueError("invalid directory length")
        expected_data_offset = _align_up(dir_offset + dir_length, DATA_ALIGN)
        if expected_data_offset > U64_MAX or data_offset != expected_data_offset:
            raise ValueError("invalid data offset")
        if file_size != actual_size:
            raise ValueError("file size mismatch")
        if data_offset > file_size:
            raise ValueError("data offset exceeds file size")
        if tensor_count != len(expected):
            raise ValueError(
                f"tensor count mismatch: expected {len(expected)}, got {tensor_count}"
            )

        dir_bytes = _read_exact(stream, dir_length, "directory")
        if hashlib.sha256(dir_bytes).digest() != dir_sha256:
            raise ValueError("directory checksum mismatch")
        entries = _parse_directory(dir_bytes, tensor_count, data_offset, file_size)

        if entries.keys() != expected.keys():
            missing = sorted(expected.keys() - entries.keys())
            extra = sorted(entries.keys() - expected.keys())
            raise ValueError(f"tensor names mismatch: missing={missing}, extra={extra}")
        for name, (exp_dtype, exp_shape, exp_nbytes) in expected.items():
            got_dtype, got_shape, _, got_nbytes, _ = entries[name]
            if (
                got_dtype != exp_dtype
                or got_shape != exp_shape
                or got_nbytes != exp_nbytes
            ):
                raise ValueError(f"tensor spec mismatch for {name!r}")

        ordered = sorted(entries.items(), key=lambda item: item[1][2])
        prev_end = data_offset
        for name, (_, _, offset, nbytes, _) in ordered:
            if offset < prev_end:
                raise ValueError(f"overlapping tensor range: {name!r}")
            if offset != _align_up(prev_end, TENSOR_ALIGN):
                raise ValueError(f"invalid padding gap before {name!r}")
            prev_end = offset + nbytes
        if prev_end != file_size:
            raise ValueError("file size mismatch")

        _check_zero_padding(
            stream, data_offset - (dir_offset + dir_length), "data alignment"
        )
        prev_end = data_offset
        for name, (_, _, offset, nbytes, expected_digest) in ordered:
            _check_zero_padding(stream, offset - prev_end, f"gap before {name!r}")
            hasher = hashlib.sha256()
            remaining = nbytes
            while remaining > 0:
                n = min(remaining, CHUNK_SIZE)
                block = _read_exact(stream, n, f"tensor {name!r}")
                hasher.update(block)
                remaining -= n
            if hasher.digest() != expected_digest:
                raise ValueError(f"tensor checksum mismatch: {name!r}")
            prev_end = offset + nbytes

        if prev_end != file_size:
            raise ValueError("file size mismatch")

    return {name: int(entries[name][2]) for name in specs}
