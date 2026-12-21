"""Exercise every layer with smaller hidden and FFN widths and the real GQA shape."""

import contextlib
import io
import unittest

import numpy as np

from tools.compare import compare
from tools.reference import forward, rms, teacher


class Graph(unittest.TestCase):
    def test_compare(self):
        x = np.array([1, 2, 3], dtype="f4")
        with contextlib.redirect_stdout(io.StringIO()):
            compare(x, x.copy())
            with self.assertRaises(AssertionError):
                compare(x, x + 1)
            with self.assertRaises(ValueError):
                compare(x, x[:-1])
            with self.assertRaises(ValueError):
                compare(x, x * np.nan)
            with self.assertRaises(ValueError):
                compare(np.array([1, 1]), np.array([1, 1.00001]))

    def test_schedule(self):
        # All residual output projections are exactly zero, so each skip must survive.
        weights = {}
        width = 256

        def matrix(k, n):
            return np.zeros((n, k // 256, 144), dtype="u1")

        embedding = matrix(width, 2)
        embedding[..., :2] = np.array([0.25], "<f2").view("u1")
        embedding[..., 4:8] = 1
        embedding[..., 12:16] = 1
        embedding[0, :, 16:] = 0x11
        embedding[1, :, 16:] = 0x22
        weights["token_embd"] = embedding
        weights["output_norm"] = np.ones(width, "f4")
        weights["output"] = embedding
        block = {
            name: np.ones(width, "f4")
            for name in ["attn_norm", "post_attention_norm", "post_ffw_norm", "ffn_norm"]
        }
        block.update({name: np.ones(128, "f4") for name in ["attn_q_norm", "attn_k_norm"]})
        for name in ["attn_q", "attn_gate"]:
            block[name] = matrix(width, 4096)
        for name in ["attn_k", "attn_v", "ffn_up", "ffn_gate", "ffn_down"]:
            block[name] = matrix(width, width)
        block["attn_output"] = matrix(4096, width)
        for i in range(52):
            weights.update({f"blk.{i}.{k}": v for k, v in block.items()})
        for native in (False, True):
            save = {}
            ids = np.array([0, 1])
            with contextlib.redirect_stdout(io.StringIO()):
                x = forward(weights, ids, native, save)
            expected = rms(np.broadcast_to(np.array([[0.25], [0.5]], "f4"), x.shape))
            for layer in (0, 1, 2, 3, 48, 51):
                np.testing.assert_allclose(save[f"blk.{layer}.x"], expected)
            np.testing.assert_allclose(x, rms(expected))
            logits, nll = next(teacher(weights["output"], x, ids, native))
            np.testing.assert_array_equal(logits.argmax(-1), [1, 1])
            self.assertEqual(nll.shape, (1,))
