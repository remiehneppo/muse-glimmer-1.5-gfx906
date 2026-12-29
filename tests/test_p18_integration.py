import json
import unittest
from pathlib import Path

from tools.bench_longctx import digest
from tools.report_p18_integration import distribution, summarize, validate_gateway


class IntegrationTest(unittest.TestCase):
    def test_gateway_checks(self):
        path = (
            Path(__file__).resolve().parents[1] / "docs/results/mi50-p18-gateway.json"
        )
        report = json.loads(path.read_text())
        rows, checks = report["rows"], report["checks"]
        validate_gateway(rows, checks)
        with self.assertRaises(ValueError):
            validate_gateway(rows, {**checks, "other_status": 200})
        for name, key, bad in (
            ("isolated", "cached_tokens", 1),
            ("restore", "content_sha256", "wrong"),
            ("pressure3", "cache_bytes", 129 << 20),
            ("interrupt", "cancelled", False),
        ):
            with self.assertRaises(ValueError):
                validate_gateway({**rows, name: {**rows[name], key: bad}}, checks)

    def test_integration_gate(self):
        ids = list(range(4096))
        data = {
            "command": ["b", "--serve"],
            "base_command": ["a", "--serve"],
            "tokens": 33,
            "append": 0,
            "greedy_exact": True,
            "prompt_sha256": digest(ids),
            "rows": [],
        }
        for i, tag in enumerate(["base", "new", "new", "base"] * 3):
            for n in (512, 4096):
                data["rows"].append(
                    {
                        "run": i // 2,
                        "build": tag,
                        "length": n,
                        "phase": "cold",
                        "dflash": True,
                        "cached_tokens": 0,
                        "prefill_tokens_run": n,
                        "generated_tokens": 33,
                        "prompt_sha256": digest(ids[:n]),
                        "ids_sha": str(n),
                        "dflash_skipped_prefill_tokens": 2048
                        if n == 4096 and tag == "new"
                        else 0,
                        "task_ms": 90 if tag == "new" else 100,
                        "ttft_ms": 10,
                        "decode_p95_ms": 2,
                        "power_w": 170,
                        "output_tok_j": 1,
                        "peak_vram_mib": 18000,
                    }
                )
        self.assertTrue(summarize(data, ids)["performance_gate"])
        for r in data["rows"]:
            if r["build"] == "new":
                r["decode_p95_ms"] = 2.1
        self.assertFalse(summarize(data, ids)["performance_gate"])
        data["rows"][-1]["ids_sha"] = "unexpected"
        with self.assertRaises(ValueError):
            summarize(data, ids)
        self.assertEqual(distribution([4, 6, 8, 10]), {"median": 7, "mad": 2})
