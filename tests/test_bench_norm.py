import os
import subprocess
import unittest

from tools.bench_norm import run, synthetic


@unittest.skipUnless(os.environ.get("MUSE_CHECK_NORM"), "CMake norm checker")
class NormTest(unittest.TestCase):
    def setUp(self):
        self.binary = os.environ["MUSE_CHECK_NORM"]

    def test_meta_agreement(self):
        rows = run(self.binary, synthetic())
        self.assertEqual(len(rows), 15)
        for row in rows:
            with self.subTest(k=row["k"], case=row["case"]):
                self.assertLess(row["rel_l2"], 1e-5)
                for field in ("scale_changed", "codes_changed", "sums_changed"):
                    self.assertEqual(row[field], 0)

    def test_invalid_inputs_fail_without_partial_output(self):
        _, valid = next(synthetic())
        k = 4096
        bad = [b"", valid[:-1], bytes(4), valid[:13]]
        # Damage scale, code, sum and change the original x without updating norm.
        for pos in (16 + k * 12, 20 + k * 12, -1, 19):
            blob = bytearray(valid)
            blob[pos] ^= 0x40
            bad.append(bytes(blob))
        for index, data in enumerate(bad):
            with self.subTest(index=index):
                result = subprocess.run(
                    [self.binary],
                    input=valid + data if data else data,
                    capture_output=True,
                    check=False,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")
