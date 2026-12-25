import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from tools import bench_down
from tools.checkpoint import REVISION
from tools.reference import rms


class DownTrace(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "case.bin"
        self.graph = Mock()
        self.graph.weights.return_value = (
            np.zeros((4, 128), "u1"),
            np.ones((4, 1), "f2"),
            np.zeros((4, 1), "f2"),
        )
        self.graph.source.rows.return_value = np.full((1, 4), 0x3F00, "<u2")
        ffn = np.full((2, 4), 1e-4, "f4")
        self.blocks = {
            "revision": np.array(REVISION),
            "mode": np.array("meta-a8-swaBF16-globalQ4"),
            "ids": np.array([0, 1]),
            "blk.0.swiglu": np.zeros((2, 256), "f4"),
            "blk.0.residual": np.ones((2, 4), "f4"),
            "blk.0.ffn": ffn,
            "blk.0.x": 1 + rms(ffn, 1e-8, np.full((1, 4), 0.5, "f4"), True),
        }

    def prepare(self):
        with (
            patch.multiple(bench_down, HIDDEN=4, FFN=256),
            patch.object(
                bench_down, "projection", return_value=np.full((1, 4), 1e-4, "f4")
            ),
        ):
            return bench_down.prepare(self.graph, self.blocks, 0, self.path)

    def test_last_position(self):
        self.blocks["blk.0.residual"][0] = 7
        w, residual, norm, x = np.frombuffer(self.prepare(), "<f4").reshape(4, 4)
        np.testing.assert_array_equal(w, 0.5)
        np.testing.assert_array_equal(residual, 1)
        np.testing.assert_array_equal(x, residual + norm)

    def test_bad_trace_rejected_before_write(self):
        for key in ("blk.0.x", "blk.0.ffn", "blk.0.residual"):
            original = self.blocks[key].copy()
            self.blocks[key][-1, -1] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.prepare()
            self.assertFalse(self.path.exists())
            self.blocks[key] = original
