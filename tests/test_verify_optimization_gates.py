import tempfile
import unittest
from pathlib import Path

from tools import verify_optimization_gates as vog


class VerifyOptimizationGatesTests(unittest.TestCase):
    def test_occupancy_cliffs(self):
        self.assertEqual(vog.occupancy_waves_per_cu(64), 16)
        self.assertEqual(vog.occupancy_waves_per_cu(65), 12)
        self.assertEqual(vog.occupancy_waves_per_cu(84), 12)
        self.assertEqual(vog.occupancy_waves_per_cu(85), 8)
        self.assertEqual(vog.occupancy_waves_per_cu(128), 8)
        self.assertEqual(vog.occupancy_waves_per_cu(129), 4)

    def test_audit_isa_dir_pass_and_violations(self):
        good_meta = """
        .name: kernel_a
        .wavefront_size: 64
        .private_segment_fixed_size: 0
        .group_segment_fixed_size: 8192
        .vgpr_count: 64
        .sgpr_count: 24
        .name: kernel_b
        .wavefront_size: 64
        .private_segment_fixed_size: 0
        .group_segment_fixed_size: 16384
        .vgpr_count: 84
        .sgpr_count: 32
        """
        bad_meta = """
        .name: kernel_spill
        .wavefront_size: 32
        .private_segment_fixed_size: 16
        .vgpr_count: 130
        """
        with tempfile.TemporaryDirectory() as tmp:
            isa_dir = Path(tmp)
            (isa_dir / "gemm.metadata").write_text(good_meta)
            report = vog.audit_isa_dir(isa_dir)
            self.assertTrue(report["ok"])
            self.assertEqual(report["kernels"], 2)
            self.assertEqual(report["occupancy_buckets"]["16w"], 1)
            self.assertEqual(report["occupancy_buckets"]["12w"], 1)

            (isa_dir / "bad.metadata").write_text(bad_meta)
            bad_report = vog.audit_isa_dir(isa_dir)
            self.assertFalse(bad_report["ok"])
            self.assertEqual(len(bad_report["violations"]), 2)

    def test_check_sdc_determinism(self):
        ok, hashes = vog.check_sdc_determinism(["1,2,3", "1,2,3", "1,2,3"])
        self.assertTrue(ok)
        self.assertEqual(len(set(hashes)), 1)

        bad, hashes_bad = vog.check_sdc_determinism(["1,2,3", "1,2,4"])
        self.assertFalse(bad)
        self.assertEqual(len(set(hashes_bad)), 2)


if __name__ == "__main__":
    unittest.main()
