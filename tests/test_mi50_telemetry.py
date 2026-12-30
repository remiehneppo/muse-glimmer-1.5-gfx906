import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

from tools import mi50_telemetry as tel


class Mi50TelemetryTests(unittest.TestCase):
    def _build_mock_sysfs(self, root: Path, power_file: str = "power1_input", umc_ue: int = 0):
        dev = root / "card0" / "device"
        hwmon = dev / "hwmon" / "hwmon4"
        ras = dev / "ras"
        hwmon.mkdir(parents=True)
        ras.mkdir(parents=True)

        (dev / "vendor").write_text("0x1002\n")
        (dev / "device").write_text("0x66a0\n")
        (dev / "vbios_version").write_text("113-D1640200-043\n")
        (dev / "pp_dpm_sclk").write_text("0: 925Mhz\n1: 1556Mhz *\n2: 1800Mhz\n")
        (dev / "pp_dpm_mclk").write_text("0: 350Mhz\n1: 1000Mhz *\n")
        (dev / "pp_dpm_fclk").write_text("0: 550Mhz\n6: 1080Mhz *\n7: 1278Mhz\n")
        (dev / "gpu_busy_percent").write_text("99\n")
        (dev / "mem_busy_percent").write_text("55\n")

        (hwmon / power_file).write_text("175000000\n")
        (hwmon / "power1_cap").write_text("178000000\n")
        (hwmon / "freq1_input").write_text("1556000000\n")
        (hwmon / "freq2_input").write_text("1000000000\n")
        (hwmon / "in0_input").write_text("950\n")
        (hwmon / "temp1_input").write_text("42000\n")
        (hwmon / "temp1_label").write_text("edge\n")
        (hwmon / "temp2_input").write_text("64000\n")
        (hwmon / "temp2_label").write_text("junction\n")
        (hwmon / "temp3_input").write_text("58000\n")
        (hwmon / "temp3_label").write_text("mem\n")

        (ras / "umc_err_count").write_text(f"ue: {umc_ue}\nce: 0\n")
        (ras / "gfx_err_count").write_text("ue: 0\nce: 0\n")
        return dev

    def test_fail_before_load_for_incomplete_or_dirty_ras(self):
        for counts in ("ue: 0", "ce: 0", "ue: 0\nce: 1", ""):
            with self.subTest(counts=counts), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                dev = self._build_mock_sysfs(root)
                (dev / "ras/gfx_err_count").write_text(counts)
                snapshot = tel.read_ras_snapshot(dev)
                self.assertFalse(tel.compute_ecc_delta(snapshot, snapshot)[1])
                self.assertFalse(tel.inspect_device(root)["ecc_clean"])
                with self.assertRaisesRegex(RuntimeError, "ECC"):
                    tel.run_with_telemetry(["never-execute"], sysfs_root=root)

    def test_parse_dpm_and_ras(self):
        entries, active = tel.parse_dpm_table("0: 550Mhz\n6: 1080Mhz *\n7: 1278Mhz\n")
        self.assertEqual(active, 1080)
        self.assertEqual(len(entries), 3)
        self.assertEqual(tel.parse_ras_counts("ue: 2\nce: 5\n"), {"ue": 2, "ce": 5})

    def test_inspect_power_input_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_mock_sysfs(root, power_file="power1_input")
            snap = tel.inspect_device(sysfs_root=root)
            self.assertEqual(snap["power_source"], "power1_input")
            self.assertAlmostEqual(snap["power_w"], 175.0)
            self.assertAlmostEqual(snap["power_cap_w"], 178.0)
            self.assertEqual(snap["active_mhz"]["fclk"], 1080)
            self.assertTrue(snap["ecc_clean"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_mock_sysfs(root, power_file="power1_average", umc_ue=1)
            snap = tel.inspect_device(sysfs_root=root)
            self.assertEqual(snap["power_source"], "power1_average")
            self.assertAlmostEqual(snap["power_w"], 175.0)
            self.assertFalse(snap["ecc_clean"])

    def test_summarize_energy_and_ecc_delta(self):
        samples = [
            {
                "sclk_mhz": 1500.0,
                "mclk_mhz": 1000.0,
                "fclk_mhz": 1080.0,
                "power_w": 170.0,
                "vddgfx_mv": 940.0,
                "temps_c": {"junction": 60.0},
            },
            {
                "sclk_mhz": 1600.0,
                "mclk_mhz": 1000.0,
                "fclk_mhz": 1080.0,
                "power_w": 180.0,
                "vddgfx_mv": 950.0,
                "temps_c": {"junction": 68.0},
            },
        ]
        before = {"umc_err_count": {"ue": 0, "ce": 0}}
        after_ok = {"umc_err_count": {"ue": 0, "ce": 0}}
        summary = tel.summarize_samples(samples, 2.0, before, after_ok, tokens=100)
        self.assertAlmostEqual(summary["power_mean_w"], 175.0)
        self.assertAlmostEqual(summary["energy_j"], 350.0)
        self.assertAlmostEqual(summary["j_per_tok"], 3.5)
        self.assertAlmostEqual(summary["tok_per_j"], 100.0 / 350.0, places=5)
        self.assertEqual(summary["junction_max_c"], 68.0)
        self.assertTrue(summary["ecc_ok"])

        after_bad = {"umc_err_count": {"ue": 0, "ce": 1}}
        bad_summary = tel.summarize_samples(samples, 2.0, before, after_bad, tokens=100)
        self.assertFalse(bad_summary["ecc_ok"])
        self.assertEqual(bad_summary["ecc_delta"]["umc_err_count"]["ce"], 1)

        # Missing/empty ECC snapshots must fail closed.
        self.assertFalse(tel.compute_ecc_delta({}, {})[1])
        self.assertFalse(tel.compute_ecc_delta(before, {})[1])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev = self._build_mock_sysfs(root)
            for p in (dev / "ras").glob("*"):
                p.unlink()
            snap_empty = tel.inspect_device(sysfs_root=root)
            self.assertFalse(snap_empty["ecc_available"])
            self.assertFalse(snap_empty["ecc_clean"])

    def test_cli_inspect_and_ecc_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_mock_sysfs(root)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = tel.main(["--sysfs-root", str(root), "--inspect"])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["active_mhz"]["sclk"], 1556)

            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = tel.main(
                    [
                        "--sysfs-root",
                        str(root),
                        "--tokens",
                        "16",
                        "--",
                        sys.executable,
                        "-c",
                        "print('ok')",
                    ]
                )
            self.assertEqual(rc2, 0)
            res = json.loads(buf2.getvalue())
            self.assertTrue(res["ecc_ok"])
            self.assertEqual(res["tokens"], 16)

    def test_card_path_traversal_and_non_mi50_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev = self._build_mock_sysfs(root)
            for card in ("../card0", "card0/../../etc", "foo/bar"):
                with self.subTest(card=card):
                    with self.assertRaises(ValueError):
                        tel.find_mi50_card(sysfs_root=root, card=card)
            (dev / "vendor").write_text("0x1234\n")
            (dev / "device").write_text("0x5678\n")
            with self.assertRaises(RuntimeError):
                tel.find_mi50_card(sysfs_root=root, card="card0")
            self.assertEqual(
                tel.find_mi50_card(sysfs_root=root, card="card0", allow_fallback=True),
                dev,
            )

    def test_bad_pages_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev = self._build_mock_sysfs(root)
            snap = tel.inspect_device(sysfs_root=root)
            self.assertEqual(snap["bad_pages_count"], 0)
            self.assertEqual(snap["bad_pages"], [])
            (dev / "ras" / "gpu_vram_bad_pages").write_text(
                "0x00001000 : 0x00001000 : R\n0x00002000 : 0x00002000 : R\n"
            )
            snap = tel.inspect_device(sysfs_root=root)
            self.assertEqual(snap["bad_pages_count"], 2)
            self.assertEqual(
                snap["bad_pages"],
                ["0x00001000 : 0x00001000 : R", "0x00002000 : 0x00002000 : R"],
            )
            self.assertTrue(snap["ecc_clean"])

    def test_cli_ecc_error_returns_exit_code_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_mock_sysfs(root, umc_ue=1)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = tel.main(
                    [
                        "--sysfs-root",
                        str(root),
                        "--out",
                        str(root / "err.json"),
                        "--",
                        sys.executable,
                        "-c",
                        "print(1)",
                    ]
                )
            self.assertEqual(rc, 2)
            data = json.loads(buf.getvalue())
            self.assertFalse(data["ok"])
            self.assertIn("ECC", data["error"])
            self.assertEqual(json.loads((root / "err.json").read_text()), data)


if __name__ == "__main__":
    unittest.main()
