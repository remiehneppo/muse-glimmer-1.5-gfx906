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
        # Alphabetical YAML order matching real `llvm-readelf -hn` output.
        good_meta = """amdhsa.kernels:
  - .args:
      - .offset: 0
    .group_segment_fixed_size: 8192
    .name: kernel_a
    .private_segment_fixed_size: 0
    .sgpr_count: 24
    .sgpr_spill_count: 0
    .uses_dynamic_stack: false
    .vgpr_count: 64
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .args:
      - .offset: 0
    .group_segment_fixed_size: 16384
    .name: kernel_b
    .private_segment_fixed_size: 0
    .sgpr_count: 32
    .sgpr_spill_count: 0
    .uses_dynamic_stack: false
    .vgpr_count: 84
    .vgpr_spill_count: 0
    .wavefront_size: 64
"""
        bad_meta = """amdhsa.kernels:
  - .args:
      - .offset: 0
    .group_segment_fixed_size: 0
    .name: kernel_spill
    .private_segment_fixed_size: 16
    .sgpr_spill_count: 0
    .uses_dynamic_stack: true
    .vgpr_count: 130
    .vgpr_spill_count: 4
    .wavefront_size: 32
"""
        with tempfile.TemporaryDirectory() as tmp:
            isa_dir = Path(tmp)
            (isa_dir / "gemm.metadata").write_text(good_meta)
            parsed = vog.parse_isa_metadata(good_meta, unit="gemm")
            self.assertEqual(parsed[0]["name"], "kernel_a")
            self.assertEqual(parsed[0]["group_segment_fixed_size"], 8192)
            self.assertEqual(parsed[1]["name"], "kernel_b")
            self.assertEqual(parsed[1]["group_segment_fixed_size"], 16384)
            report = vog.audit_isa_dir(isa_dir)
            self.assertTrue(report["ok"])
            self.assertEqual(report["kernels"], 2)
            self.assertEqual(report["occupancy_buckets"]["16w"], 1)
            self.assertEqual(report["occupancy_buckets"]["12w"], 1)

            (isa_dir / "bad.metadata").write_text(bad_meta)
            bad_report = vog.audit_isa_dir(isa_dir)
            self.assertFalse(bad_report["ok"])
            self.assertEqual(len(bad_report["violations"]), 4)

    def test_empty_metadata_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "empty.metadata").write_text("")
            report = vog.audit_isa_dir(Path(tmp))
            self.assertFalse(report["ok"])
            self.assertTrue(report["violations"])

    def test_missing_required_unit_fails_closed(self):
        good = "amdhsa.kernels:\n  - .name: k\n    .private_segment_fixed_size: 0\n    .sgpr_spill_count: 0\n    .vgpr_spill_count: 0\n    .uses_dynamic_stack: false\n    .wavefront_size: 64\n"
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "gemm.metadata").write_text(good)
            self.assertFalse(vog.audit_isa_dir(Path(tmp), required_units=("muse_run",))["ok"])
            self.assertTrue(vog.audit_isa_dir(Path(tmp), required_units=("gemm",))["ok"])

    def test_kernel_name_without_args_parses(self):
        text = "amdhsa.kernels:\n  - .name: direct_kernel\n    .private_segment_fixed_size: 0\n    .sgpr_spill_count: 0\n    .vgpr_spill_count: 0\n    .uses_dynamic_stack: false\n    .wavefront_size: 64\n"
        parsed = vog.parse_isa_metadata(text, unit="u")
        self.assertEqual(parsed[0]["name"], "direct_kernel")

    def test_sgpr_spill_allowlist(self):
        def meta(name, spill):
            return f"amdhsa.kernels:\n  - .name: {name}\n    .private_segment_fixed_size: 0\n    .sgpr_spill_count: {spill}\n    .vgpr_spill_count: 0\n    .uses_dynamic_stack: false\n    .wavefront_size: 64\n"
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "gemm.metadata").write_text(meta("small_m_gemmILj16E", 65))
            self.assertTrue(vog.audit_isa_dir(Path(tmp))["ok"])
            (Path(tmp) / "gemm.metadata").write_text(meta("small_m_gemmILj16E", 66))
            self.assertFalse(vog.audit_isa_dir(Path(tmp))["ok"])
            (Path(tmp) / "gemm.metadata").unlink()
            (Path(tmp) / "muse_run.metadata").write_text(meta("small_m_gemmILj16E", 1))
            self.assertFalse(vog.audit_isa_dir(Path(tmp))["ok"])
            (Path(tmp) / "muse_run.metadata").write_text(meta("attention_splitk_reduce_long", 4))
            self.assertFalse(vog.audit_isa_dir(Path(tmp))["ok"])
            (Path(tmp) / "muse_run.metadata").write_text(meta("other_kernel", 10))
            self.assertFalse(vog.audit_isa_dir(Path(tmp))["ok"])

    def test_expected_isa_units(self):
        expected = ("probe", "unpack", "norm", "swiglu", "gemm", "w4a16", "lm_head", "attention", "kv_q4", "muse_run", "spec_sampling", "bench_dflash_context", "bench_vision")
        self.assertEqual(len(expected), 13)
        for unit in expected:
            self.assertIn(unit, vog.EXPECTED_ISA_UNITS)
        self.assertEqual(tuple(vog.EXPECTED_ISA_UNITS), expected)

    def test_check_sdc_determinism(self):
        ok, hashes = vog.check_sdc_determinism(["1,2,3", "1,2,3", "1,2,3"])
        self.assertTrue(ok)
        self.assertEqual(len(set(hashes)), 1)

        bad, hashes_bad = vog.check_sdc_determinism(["1,2,3", "1,2,4"])
        self.assertFalse(bad)
        self.assertEqual(len(set(hashes_bad)), 2)

        self.assertFalse(vog.check_sdc_determinism(["1,2,3"])[0])
        self.assertFalse(vog.check_sdc_determinism(["", ""])[0])


if __name__ == "__main__":
    unittest.main()
