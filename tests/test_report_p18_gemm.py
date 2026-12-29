import unittest

from tools.report_p18_gemm import validate_tiles


class GemmGridTest(unittest.TestCase):
    def test_complete_grid_and_rejections(self):
        rows = [
            {
                "m": m,
                "n": n,
                "k": k,
                "kernel": name,
                "local": 0,
                "lds": 16384,
                "p50_us": 10,
                "p95_us": 12,
            }
            for m in (64, 128, 256, 512)
            for n, k in ((39936, 6656), (6656, 19968))
            for name in ("engine_64x64", "two_blocks", "next_group")
        ]
        validate_tiles(rows)
        for bad in (
            rows[:-1],
            rows + rows[:1],
            [{**rows[0], "local": 16}, *rows[1:]],
            [{**rows[0], "p95_us": 9}, *rows[1:]],
        ):
            with self.assertRaises(ValueError):
                validate_tiles(bad)
