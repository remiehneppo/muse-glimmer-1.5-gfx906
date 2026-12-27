import unittest

from tools import bench_load


class BenchLoadTests(unittest.TestCase):
    def test_compute_phase_rates(self):
        startup = {
            "open_ms": 100.0,
            "read_ms": 2000.0,
            "sha256_ms": 2500.0,
            "h2d_ms": 1200.0,
            "norms_ms": 50.0,
            "verify_rb_ms": 5.0,
            "repack_ms": 50.0,
            "total_ms": 6000.0,
            "weight_bytes": 14_000_000_000,
            "tensor_count": 418,
            "verify_sha": True,
        }
        rates = bench_load.compute_phase_rates(startup)
        self.assertAlmostEqual(rates["read_gb_s"], 7.0)
        self.assertAlmostEqual(rates["sha256_gb_s"], 5.6)
        self.assertAlmostEqual(rates["h2d_gb_s"], 11.67, places=2)
        self.assertAlmostEqual(rates["repack_gb_s"], 560.0)

        no_sha = dict(startup, verify_sha=False)
        self.assertIsNone(bench_load.compute_phase_rates(no_sha)["sha256_gb_s"])

    def test_summarize_breakdown_median_and_bottleneck(self):
        rows = [
            {
                "build": "candidate",
                "startup": {
                    "open_ms": 10.0,
                    "read_ms": 500.0,
                    "sha256_ms": 2200.0,
                    "h2d_ms": 1100.0,
                    "norms_ms": 20.0,
                    "verify_rb_ms": 2.0,
                    "repack_ms": 55.0,
                    "total_ms": 3887.0,
                    "weight_bytes": 14_000_000_000,
                    "tensor_count": 418,
                    "verify_sha": True,
                },
            },
            {
                "build": "candidate",
                "startup": {
                    "open_ms": 14.0,
                    "read_ms": 700.0,
                    "sha256_ms": 2600.0,
                    "h2d_ms": 1300.0,
                    "norms_ms": 30.0,
                    "verify_rb_ms": 4.0,
                    "repack_ms": 65.0,
                    "total_ms": 4713.0,
                    "weight_bytes": 14_000_000_000,
                    "tensor_count": 418,
                    "verify_sha": True,
                },
            },
        ]
        summary = bench_load.summarize_breakdown(rows)["candidate"]
        self.assertEqual(summary["runs"], 2)
        self.assertAlmostEqual(summary["median_ms"]["sha256_ms"], 2400.0)
        self.assertAlmostEqual(summary["median_ms"]["repack_ms"], 60.0)
        self.assertEqual(summary["top_bottleneck"], "sha256_ms")

    def test_direct_io_flag_accepted(self):
        import io
        from contextlib import redirect_stderr
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                bench_load.main(["--direct-io", "--runs", "0"])


if __name__ == "__main__":
    unittest.main()
