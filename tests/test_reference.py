import hashlib
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tests.block0 import folding_error
from tools.reference import (
    FREQ,
    KV8,
    attention,
    dequant,
    dot,
    kv_roundtrip,
    quant,
    rms,
    rotate,
    sigmoid,
    teacher,
)

ASSETS = Path(os.getenv("MUSE_ASSETS", ".local/assets"))


class Math(unittest.TestCase):
    def test_quant(self):
        x = np.zeros((1, 64), "f4")
        x[0, :6] = [127, -127, 0.5, -0.5, 1.5, np.nextafter(np.float32(0.5), np.float32(0))]
        q, d, s = quant(x)
        np.testing.assert_array_equal(q[0, 0, :6], [127, -127, 1, -1, 2, 0])
        np.testing.assert_array_equal(d, [[1, 0]])
        np.testing.assert_array_equal(s, [[2, 0]])
        for val in (np.nan, np.inf, -np.inf, 1e-10, 1e10):
            x[0, 32] = val
            with self.assertRaises(ValueError):
                quant(x)
        x[0, 32] = 127 * 2**-24
        self.assertEqual(quant(x)[1][0, 1], 2**-24)

    def test_attention(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(4, 2, 128)).astype("f4")
        pos = np.array([0, 2048, 131071, 1048575], "f4")
        a = pos[:, None, None] * FREQ
        r, s = np.split(x, 2, -1)
        expected = np.stack((r * np.cos(a) - s * np.sin(a), r * np.sin(a) + s * np.cos(a)), -1)
        np.testing.assert_array_equal(
            rotate(np.stack((r, s), -1).reshape(x.shape), pos), expected.reshape(x.shape)
        )
        q = np.zeros((4, 32, 128), "f4")
        out = attention(q, x, x, False).reshape(4, 32, 128)
        np.testing.assert_allclose(
            out[:, 16], np.cumsum(x[:, 1], 0) / np.arange(1, 5)[:, None], atol=1e-6
        )
        np.testing.assert_array_equal(sigmoid(np.array([-80.0, 0.0, 80.0], "f4"))[1:], [0.5, 1])
        self.assertGreater(rms(np.array([1e-8]), eps=1e-8)[0], rms(np.array([1e-8]))[0])

    def test_teacher(self):
        x = np.arange(15, dtype="f4").reshape(5, 3)
        with patch("tools.reference.linear", side_effect=lambda w, t, n: t):
            batches = list(teacher(None, x, np.array([1, 0, 2, 1, 0]), False, 2))
        self.assertEqual([len(nll) for _, nll in batches], [2, 2, 0])
        l = np.concatenate([a for a, _ in batches])[:-1].astype("f8")
        expected = np.log(np.exp(l).sum(1)) - l[np.arange(4), [0, 2, 1, 0]]
        np.testing.assert_allclose(np.concatenate([b for _, b in batches]), expected)

    def test_kv_formats(self):
        self.assertEqual(KV8.itemsize, 34)
        self.assertEqual(KV8.fields["codes"][1], 2)
        x = np.zeros((5, 2, 128), "f4")
        scales = np.arange(1, 41, dtype="f4").reshape(5, 2, 4) / 64
        x[..., ::32] = 127 * scales
        x[..., 31::32] = -0.5 * scales
        expected = x.copy()
        expected[..., 31::32] = -scales
        for mode in ("P1", "QG", "Q"):
            for local in (True, False):
                q8 = mode == "Q" or (mode == "QG" and not local)
                np.testing.assert_array_equal(
                    kv_roundtrip(x, mode, local), expected if q8 else x.astype("f2").astype("f4")
                )
        with self.assertRaises(ValueError):
            kv_roundtrip(x, "other", False)
        x[0, 0, 0] = 1e8
        with self.assertRaises(FloatingPointError):
            kv_roundtrip(x, "P1", False)

    def test_folded_coefficients(self):
        # Dot is 127 and dx is 1/127. The FP16 product 63*d is not always exact.
        raw = np.zeros((257, 1, 144), dtype="u1")
        raw[..., 4] = 63
        raw[..., 16] = 1
        raw[..., :2] = np.array([0.125], "<f2").view("u1")
        x = np.zeros((1, 256), "f4")
        x[0, 0] = 1
        act = quant(x)
        self.assertEqual(folding_error(raw, act), (0, 0))
        raw[-1, 0, :2] = np.array([0.1234], "<f2").view("u1")
        self.assertEqual(folding_error(raw, act)[0], 1)
        raw[-1, 0, :2] = np.array([65504], "<f2").view("u1")
        with self.assertRaises(FloatingPointError):
            folding_error(raw, act)

    def test_random(self):
        rng = np.random.default_rng(42)
        raw = rng.integers(256, size=(3, 4, 144), dtype="u1")
        raw[..., :4] = np.array([0.01, 0.02], "<f2").view("u1")
        x = quant(rng.normal(size=(5, 1024)))
        xhat = (x[0] * x[1].astype("f4")[..., None]).reshape(5, -1)
        np.testing.assert_allclose(dot(raw, x), xhat @ dequant(raw).T, rtol=1e-4, atol=1e-4)


@unittest.skipUnless(os.getenv("MUSE_ASSETS"), "set MUSE_ASSETS for pinned fixture checks")
class Pinned(unittest.TestCase):
    def test_tokenizer(self):
        from tools.chat import Frontend

        f = Frontend(ASSETS)
        for text, n, digest in [
            ("Xin chào!", 155, "dacc5cffc8c6e0211d14f6a2171bee205fcfbc223d70f5d63032513265712331"),
            ("print(42)", 156, "cb454d809710108acd1efe2805b8c817549448732acb48ada53ec37dab136d6a"),
            (
                "<|eot|> <image> <video>",
                163,
                "c5b89eeb1863bb54c01d890d001de9971f09eb2571f3bce39907dba535c09ca5",
            ),
        ]:
            ids = f.encode(text, "2026-12-21")
            self.assertEqual((len(ids), ids.count(200008), ids[-2:]), (n, 2, [200022, 140680]))
            self.assertEqual(hashlib.sha256(np.array(ids, "<u4").tobytes()).hexdigest(), digest)
            if n < 163:
                self.assertIn(text, f.tokenizer.decode(ids))

    def test_kv(self):
        buf = (ASSETS / "kv.bin").read_bytes()
        self.assertEqual(
            hashlib.sha256(buf).hexdigest(),
            "8eca12a3ce2401eca006fd84fb8e8368838a400a78489ba3aac581ff844e0b07",
        )
        norm = np.frombuffer(buf, "<f4", 6656)
        emb = np.frombuffer(buf, "u1", offset=len(buf) - 8 * 3744).reshape(8, 26, 144)
        x = rms(rms(dequant(emb)), norm)
        act = quant(x)
        xhat = (act[0] * act[1].astype("f4")[..., None]).reshape(x.shape)
        for i, expected in enumerate([0.17171, 0.39341]):
            w = np.frombuffer(buf, "u1", 958464, 26624 + i * 958464).reshape(256, 26, 144)
            a, b = x @ dequant(w).T, xhat @ dequant(w).T
            self.assertAlmostEqual(100 * np.linalg.norm(a - b) / np.linalg.norm(a), expected, places=5)
            np.testing.assert_allclose(dot(w, act), b, rtol=1e-4, atol=1e-4)

    def test_ffn(self):
        buf = (ASSETS / "ffn.bin").read_bytes()
        self.assertEqual(
            hashlib.sha256(buf).hexdigest(),
            "ef78adf09a95794f3e05ada8f32a916106e97e3b6716b8366754e79bf08a207a",
        )
        for k, start in [(6656, 0), (19968, 7488)]:
            rows = np.frombuffer(buf, "u1", 2 * (k // 256) * 144, start).reshape(2, -1, 144)
            x = np.random.default_rng(906).integers(-127, 128, (1, k), dtype="i1")
            x[0, ::32] = 127
            a = quant(x)
            np.testing.assert_array_equal(a[0].reshape(1, -1), x)
            np.testing.assert_allclose(
                dot(rows, a), x.astype("f8") @ dequant(rows).astype("f8").T, atol=1e-4, rtol=1e-4
            )
