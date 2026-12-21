"""Exercise the C++ diagnostic writer and independent CPU rounding against NumPy."""

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.index import SHA
from tools.reference import quant
from tools.trace import SHAPES, check_layer, read_trace


def replay(executable, fixture, length, layers, chunk):
    source = io.BytesIO()
    for start in range(0, length, chunk):
        end = min(start + chunk, length)
        for layer in layers:
            source.write(f"{layer} {start} {end - start}\n".encode())
            for role in SHAPES:
                source.write(fixture[f"blk.{layer}.{role}"][start:end].astype("<f4").tobytes())
    return subprocess.check_output([executable], input=source.getvalue())


def synthetic():
    rng = np.random.default_rng(906)
    saved = {"ids": np.array([200000, 1, 2])}
    for layer in (0, 1, 2, 3, 48, 51):
        for role, shape in SHAPES.items():
            name = f"blk.{layer}.{role}"
            x = rng.standard_normal((3, *shape), dtype="f4")
            saved[name] = x
            if role in ("b", "z"):
                x[0, :32] = 0
                x[0, 32:64] = 0
                x[0, 32:35] = [127, 0.5, -0.5]
                for key, field in zip(("codes", "dx", "sum"), quant(x), strict=True):
                    saved[name + "." + key] = field
    return saved


class Trace(unittest.TestCase):
    def test_invalid_header_and_short_read(self):
        for data in (b"", b"blk.0.q 1 1 16384\n", b"blk.0.q 0 1 16384\n\0"):
            with self.assertRaises(ValueError):
                check_layer(io.BytesIO(data), {}, 0, 0, 1)

    @unittest.skipUnless(os.getenv("MUSE_TRACE_TEST"), "build trace-test first")
    def test_replay(self):
        fixture = synthetic()
        raw = replay(os.environ["MUSE_TRACE_TEST"], fixture, 3, (0, 1, 2, 3, 48, 51), 2)
        logits = np.zeros(202048, "<f4")
        logits[7:9] = 1
        raw += (
            b"logits 2 1 808192\n"
            + logits.tobytes()
            + b"greedy 2 1 4\n"
            + (7).to_bytes(4, "little")
        )
        with contextlib.redirect_stdout(io.StringIO()):
            np.testing.assert_array_equal(read_trace(io.BytesIO(raw), fixture, 2), logits)
            for marker, byte, error in [
                (b"blk.0.b.a8 0 2 ", 4, "codes K03"),
                (b"blk.0.z.a8 0 2 ", 2, "sum K03"),
                (b"blk.0.z.a8 0 2 ", 0, "dx K03"),
                (b"blk.51.x 2 1 ", 0, "x token=2"),
            ]:
                start = raw.index(b"\n", raw.index(marker)) + 1 + byte
                bad = bytearray(raw)
                if marker.startswith(b"blk.51"):
                    bad[start : start + 4] = np.float32(12345).tobytes()
                else:
                    bad[start] ^= 1
                with self.assertRaisesRegex(ValueError, error):
                    read_trace(io.BytesIO(bad), fixture, 2)
            for bad, error in [
                (raw[:-1], "truncated greedy"),
                (raw + b"x", "trailing"),
                (raw[:-4] + (8).to_bytes(4, "little"), "device greedy"),
            ]:
                with self.assertRaisesRegex(ValueError, error):
                    read_trace(io.BytesIO(bad), fixture, 2)

        # Send more than a pipe buffer through the complete CLI comparator.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            np.savez(root / "blocks.npz", **fixture, native=True, kv="QG", sha=SHA)
            np.savez(root / "head-0.npz", logits=np.stack([logits] * 3))
            (root / "trace.bin").write_bytes(raw)
            engine = root / "replay"
            engine.write_text(
                "#!/bin/sh\n"
                'test "$2 $3 $4 $5" = "trace 3 2 QG" || exit 1\n'
                'test "$(cat)" = "200000 1 2" || exit 1\n'
                'cat "$1/trace.bin"\n'
            )
            engine.chmod(0o700)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tools.compare",
                    root,
                    root,
                    "--engine",
                    engine,
                    "--chunk",
                    "2",
                    "--trace",
                ],
                stdout=subprocess.DEVNULL,
                check=True,
                timeout=30,
            )
