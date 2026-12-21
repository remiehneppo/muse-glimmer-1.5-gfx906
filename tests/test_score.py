import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.index import SHA
from tools.score import score


class Scoring(unittest.TestCase):
    def test_boundary_and_ties(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder) / "a", Path(folder) / "b"
            ids = np.zeros(17, dtype="i4")
            for f in (a, b):
                f.mkdir()
                np.savez(f / "blocks.npz", ids=ids, native=f == b, kv="P1", sha=SHA)
                x = np.zeros((16, 202048), "f4")
                x[:, 0:5] = 1
                if f == b:
                    x[-1, 6] = 2
                loss = np.log(np.exp(x.astype("f8")).sum(1)) - x[:, 0]
                np.savez(f / "head-0.npz", logits=x, nll=loss)
                np.savez(f / "head-1.npz", logits=np.zeros((1, 202048), "f4"), nll=[])
            result = score(a, b)
            self.assertEqual(result["targets"], 16)
            self.assertEqual(result["top1"], 15 / 16)
            self.assertEqual(result["top5_overlap"], 15.8 / 16)
            self.assertEqual(result["first_different_target_index"], 16)
            self.assertGreater(result["relative_ppl_change"], 0)
            self.assertLess(result["cosine"], 1)
            np.savez(b / "head-0.npz", logits=x, nll=loss + 1)
            with self.assertRaisesRegex(ValueError, "NLL inconsistent"):
                score(a, b)
            np.savez(b / "blocks.npz", ids=ids + 1, native=True, kv="P1", sha=SHA)
            with self.assertRaisesRegex(ValueError, "different token"):
                score(a, b)
