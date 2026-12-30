import hashlib
import struct
import tempfile
import tracemalloc
import unittest
from array import array
from pathlib import Path

from tools.checkpoint import REVISION
from tools.container import (
    DATA_ALIGN,
    DTYPES,
    ENTRY_STRUCT,
    HEADER_SIZE,
    HEADER_STRUCT,
    LAYOUT_ID,
    MAGIC,
    TENSOR_ALIGN,
    U64_MAX,
    VERSION,
    _align_up,
    open_container,
    write,
)


def _resign(raw, *, dir_bytes=None, **header_overrides):
    fields = list(HEADER_STRUCT.unpack_from(raw, 0))
    names = (
        "magic",
        "version",
        "layout_id",
        "data_align",
        "tensor_align",
        "tensor_count",
        "reserved",
        "dir_offset",
        "dir_length",
        "data_offset",
        "file_size",
        "revision",
        "dir_sha256",
        "header_sha256",
    )
    values = dict(zip(names, fields))
    if dir_bytes is not None:
        raw_tail = raw[values["data_offset"] :]
        values["dir_length"] = len(dir_bytes)
        values["data_offset"] = _align_up(HEADER_SIZE + len(dir_bytes), DATA_ALIGN)
        values["dir_sha256"] = hashlib.sha256(dir_bytes).digest()
        padding = b"\x00" * (values["data_offset"] - HEADER_SIZE - len(dir_bytes))
        body = dir_bytes + padding + raw_tail
        values["file_size"] = HEADER_SIZE + len(body)
    else:
        body = raw[HEADER_SIZE:]
        if "dir_sha256" not in header_overrides:
            d0 = values["dir_offset"]
            d1 = d0 + values["dir_length"]
            values["dir_sha256"] = hashlib.sha256(raw[d0:d1]).digest()
    values.update(header_overrides)
    if "header_sha256" not in header_overrides:
        prefix = HEADER_STRUCT.pack(*(values[n] for n in names[:-1]), b"\x00" * 32)[
            :-32
        ]
        values["header_sha256"] = hashlib.sha256(prefix).digest()
    header = HEADER_STRUCT.pack(*(values[n] for n in names))
    return header + body


def _make_entry(name, dtype, shape, offset, nbytes, payload, *, reserved=0, code=None):
    name_bytes = name.encode("utf-8") if isinstance(name, str) else name
    dtype_code = DTYPES[dtype][0] if code is None else code
    digest = hashlib.sha256(payload).digest()
    return (
        ENTRY_STRUCT.pack(
            len(name_bytes), dtype_code, len(shape), reserved, offset, nbytes, digest
        )
        + name_bytes
        + struct.pack(f"<{len(shape)}Q", *shape)
    )


class TestContainer(unittest.TestCase):
    def _sample(self):
        specs = {
            "w_u8": ("U8", (3, 5)),
            "s_f16": ("F16", (128,)),
            "n_bf16": ("BF16", (129,)),
            "tail_u8": ("U8", (1,)),
        }
        u8_bytes = bytes(range(15))
        f16_vals = array("H", range(128))
        bf16_bytes = bytes((i * 37) & 0xFF for i in range(129 * 2))
        tail_bytes = b"\xab"
        data = {
            "w_u8": u8_bytes,
            "s_f16": f16_vals.tobytes(),
            "n_bf16": bf16_bytes,
            "tail_u8": tail_bytes,
        }

        def chunks(name):
            if name == "w_u8":
                yield b""
                yield u8_bytes[:7]
                yield memoryview(u8_bytes[7:])
            elif name == "s_f16":
                mv = memoryview(f16_vals)
                yield mv[:40]
                yield mv[40:]
            elif name == "n_bf16":
                yield bf16_bytes[:255]
                yield bf16_bytes[255:]
            else:
                yield tail_bytes

        return specs, data, chunks

    def test_roundtrip_and_alignment(self):
        specs, data, chunks = self._sample()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.mi50"
            written_offsets = write(path, specs, chunks)
            offsets = open_container(path, specs)
            self.assertEqual(offsets, written_offsets)
            self.assertEqual(list(offsets.keys()), list(specs.keys()))
            self.assertEqual(offsets["w_u8"], DATA_ALIGN)

            raw = path.read_bytes()
            prev_end = DATA_ALIGN
            for name in specs:
                offset = offsets[name]
                payload = data[name]
                self.assertIs(type(offset), int)
                self.assertEqual(offset % TENSOR_ALIGN, 0)
                self.assertEqual(offset, _align_up(prev_end, TENSOR_ALIGN))
                self.assertEqual(raw[prev_end:offset], b"\x00" * (offset - prev_end))
                self.assertEqual(raw[offset : offset + len(payload)], payload)
                prev_end = offset + len(payload)
            self.assertEqual(prev_end, len(raw))

            hdr = HEADER_STRUCT.unpack_from(raw, 0)
            self.assertEqual(hdr[0], MAGIC)
            self.assertEqual(hdr[1], VERSION)
            self.assertEqual(hdr[2], LAYOUT_ID)
            self.assertEqual(hdr[11], REVISION.encode("ascii"))

    def test_exact_boundary_sizes(self):
        specs = {
            "exact_256": ("U8", (256,)),
            "exact_4096": ("BF16", (2048,)),
        }
        payloads = {
            "exact_256": b"\x5a" * 256,
            "exact_4096": b"\x3c" * 4096,
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "exact.mi50"
            write(path, specs, lambda name: (payloads[name],))
            offsets = open_container(path, specs)
            self.assertEqual(offsets["exact_256"], 4096)
            self.assertEqual(offsets["exact_4096"], 4352)
            self.assertEqual(path.stat().st_size, 4352 + 4096)

    def test_invalid_specs_and_chunks(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.mi50"
            for bad_specs in (
                {},
                [],
                {"": ("U8", (1,))},
                {"a\x00b": ("U8", (1,))},
                {"a": ("I8", (1,))},
                {"a": ("U8", [1])},
                {"a": ("U8", ())},
                {"a": ("U8", (0,))},
                {"a": ("U8", (-1,))},
                {"a": ("U8", (True,))},
                {"a": ("U8", (U64_MAX, 2))},
                {"a": ("F16", (U64_MAX,))},
                {"a": ("U8", (1,) * 256)},
            ):
                with self.assertRaises((TypeError, ValueError)):
                    write(path, bad_specs, lambda _: (b"x",))
                self.assertFalse(path.exists())

            specs = {"a": ("U8", (4,))}
            with self.assertRaises(TypeError):
                write(path, specs, "not-callable")
            for bad_chunks in (
                lambda _: (b"abc",),
                lambda _: (b"abcde",),
                lambda _: ("abcd",),
                lambda _: (bytearray(b"abcd"),),
                lambda _: (memoryview(b"abcd")[::2],),
            ):
                with self.assertRaises((TypeError, ValueError)):
                    write(path, specs, bad_chunks)
                self.assertFalse(path.exists())

            def exploding(_):
                yield b"ab"
                raise RuntimeError("boom")

            with self.assertRaises(RuntimeError):
                write(path, specs, exploding)
            self.assertFalse(path.exists())
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_rejects_bad_header_and_checksums(self):
        specs, _, chunks = self._sample()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.mi50"
            write(path, specs, chunks)
            base = path.read_bytes()

            bad_cases = [
                base[: HEADER_SIZE - 1],
                _resign(base, magic=b"BADMAGIC"),
                _resign(base, version=VERSION + 1),
                _resign(base, layout_id=LAYOUT_ID + 1),
                _resign(base, data_align=512),
                _resign(base, tensor_align=128),
                _resign(base, reserved=1),
                _resign(base, revision=b"0" * 40),
                _resign(base, dir_offset=HEADER_SIZE + 8),
                _resign(base, dir_length=DATA_ALIGN),
                _resign(base, data_offset=DATA_ALIGN * 2),
                _resign(base, file_size=len(base) + 1),
                _resign(base, tensor_count=len(specs) + 1),
                _resign(base, header_sha256=b"\x00" * 32),
                _resign(base, dir_sha256=b"\x00" * 32),
                base + b"\x00",
                base[:-1],
            ]
            for idx, bad in enumerate(bad_cases):
                bad_path = Path(folder) / f"bad-{idx}.mi50"
                bad_path.write_bytes(bad)
                with self.assertRaises(ValueError, msg=f"case {idx}"):
                    open_container(bad_path, specs)

    def test_rejects_padding_and_payload_corruption(self):
        specs, _, chunks = self._sample()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.mi50"
            offsets = write(path, specs, chunks)
            base = path.read_bytes()

            # Data-alignment padding (between directory and first tensor)
            dir_len = HEADER_STRUCT.unpack_from(base, 0)[8]
            for pos in (
                HEADER_SIZE + dir_len,  # dir->data padding
                offsets["w_u8"] + 15,  # inter-tensor padding
                offsets["w_u8"],  # first tensor payload
                offsets["n_bf16"] + 10,  # middle tensor payload
                offsets["tail_u8"],  # last tensor payload
            ):
                mutated = bytearray(base)
                mutated[pos] ^= 0x01
                bad_path = Path(folder) / f"mut-{pos}.mi50"
                bad_path.write_bytes(mutated)
                with self.assertRaises(ValueError, msg=f"pos {pos}"):
                    open_container(bad_path, specs)

    def test_rejects_directory_structure_errors(self):
        specs = {"a": ("U8", (16,)), "b": ("U8", (16,))}
        pa = b"A" * 16
        pb = b"B" * 16
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ok.mi50"
            offsets = write(path, specs, lambda n: (pa if n == "a" else pb,))
            base = path.read_bytes()
            oa, ob = offsets["a"], offsets["b"]

            ea = _make_entry("a", "U8", (16,), oa, 16, pa)
            eb = _make_entry("b", "U8", (16,), ob, 16, pb)

            bad_dirs = [
                # Missing tensor
                ea,
                # Extra tensor
                ea + eb + _make_entry("c", "U8", (1,), ob + 256, 1, b"C"),
                # Duplicate name
                ea + ea,
                # Wrong dtype / shape
                _make_entry("a", "F16", (8,), oa, 16, pa) + eb,
                _make_entry("a", "U8", (4, 4), oa, 16, pa) + eb,
                # Reserved field non-zero
                _make_entry("a", "U8", (16,), oa, 16, pa, reserved=1) + eb,
                # Unknown dtype code
                _make_entry("a", "U8", (16,), oa, 16, pa, code=99) + eb,
                # Empty name / NUL / invalid UTF-8
                _make_entry(b"", "U8", (16,), oa, 16, pa) + eb,
                _make_entry(b"a\x00", "U8", (16,), oa, 16, pa) + eb,
                _make_entry(b"\xff", "U8", (16,), oa, 16, pa) + eb,
                # Zero rank / zero dim
                _make_entry("a", "U8", (), oa, 16, pa) + eb,
                _make_entry("a", "U8", (0, 16), oa, 16, pa) + eb,
                # Wrong nbytes
                _make_entry("a", "U8", (16,), oa, 15, pa[:15]) + eb,
                # Overlap (aligned to 256)
                _make_entry("a", "U8", (16,), oa, 16, pa)
                + _make_entry("b", "U8", (16,), oa, 16, pa),
                # Misaligned offset
                _make_entry("a", "U8", (16,), oa + 1, 16, pa) + eb,
                # Before data_offset
                _make_entry("a", "U8", (16,), DATA_ALIGN - TENSOR_ALIGN, 16, pa) + eb,
                # Uint64 overflow
                _make_entry("a", "U8", (16,), U64_MAX - 8, 16, pa) + eb,
                # Trailing byte in directory
                ea + eb + b"\x00",
            ]
            for idx, bad_dir in enumerate(bad_dirs):
                bad = _resign(base, dir_bytes=bad_dir)
                bad_path = Path(folder) / f"dir-{idx}.mi50"
                bad_path.write_bytes(bad)
                with self.assertRaises(ValueError, msg=f"dir case {idx}"):
                    open_container(bad_path, specs)

            # Valid-checksum extra gap (aligned to 256, zero-filled)
            gap_raw = bytearray(base[:ob])
            gap_raw.extend(b"\x00" * TENSOR_ALIGN)
            gap_raw.extend(pb)
            gap_dir = ea + _make_entry("b", "U8", (16,), ob + TENSOR_ALIGN, 16, pb)
            gap_file = _resign(bytes(gap_raw), dir_bytes=gap_dir)
            gap_path = Path(folder) / "extra-gap.mi50"
            gap_path.write_bytes(gap_file)
            with self.assertRaises(ValueError):
                open_container(gap_path, specs)

            # Caller expects different dtype/shape
            with self.assertRaises(ValueError):
                open_container(path, {"a": ("U8", (16,)), "b": ("BF16", (8,))})
            with self.assertRaises(ValueError):
                open_container(path, {"a": ("U8", (16,))})

    def test_streaming_bounded_peak_memory(self):
        total = 1 << 20
        piece = 16 << 10
        specs = {"big": ("U8", (total,))}

        def chunks(_):
            block = b"\x7e" * piece
            for _ in range(total // piece):
                yield block

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "stream.mi50"
            tracemalloc.start()
            try:
                write(path, specs, chunks)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertLess(peak, total // 2)
            offsets = open_container(path, specs)
            self.assertEqual(offsets, {"big": DATA_ALIGN})

    def test_write_fsyncs_before_replace(self):
        import os
        from unittest import mock

        events = []
        real_fsync = os.fsync
        real_replace = os.replace

        def fake_fsync(fd):
            events.append("fsync")
            return real_fsync(fd)

        def fake_replace(src, dst):
            events.append("replace")
            return real_replace(src, dst)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fsync.mi50"
            specs = {"x": ("U8", (4,))}

            def chunks(_):
                yield b"\x00" * 4

            with mock.patch(
                "os.fsync", side_effect=fake_fsync
            ), mock.patch("os.replace", side_effect=fake_replace):
                write(path, specs, chunks)
        self.assertEqual(events, ["fsync", "replace"])
