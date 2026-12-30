import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import bench_multi as bench


def sse(obj):
    return b"data: " + json.dumps(obj).encode() + b"\n"


class BenchMultiTest(unittest.TestCase):
    def test_prompt_floor_requires_every_client(self):
        args = bench.parse_args(["--min-prompt-tokens", "261600"])
        group = {"clients": 3, "rows": [{"prompt_tokens": 261600} for _ in range(3)]}
        self.assertIsNone(bench.check_group(group, args))
        for row in ({}, {"prompt_tokens": 261599}):
            group["rows"][1] = row
            self.assertIn("shorter", bench.check_group(group, args))

    def test_nonempty_sse_delta_only(self):
        lines = [
            b": keepalive\n",
            b"\n",
            sse({"choices": [{"delta": {"role": "assistant", "content": ""}}]}),
            sse({"choices": [{"delta": {"commentary": "working"}}]}),
            sse({"choices": [{"delta": {"content": "ok"}}]}),
            sse({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
            sse(
                {"choices": [], "usage": {"completion_tokens": 3, "prompt_tokens": 12}}
            ),
            b"data: [DONE]\n",
        ]
        with patch.object(bench.time, "monotonic", side_effect=[1.5, 1.6]):
            row = bench.read_stream(lines, 1, threading.Event())
        self.assertEqual(row["first_delta_ms"], 500)
        self.assertEqual(row["inter_delta_ms"], {"n": 1, "p50": 100})
        self.assertEqual(row["completion_tokens"], 3)
        self.assertNotIn("working", json.dumps(row))

    def test_stream_failures(self):
        for events in ([], [sse({"error": "failed"})], [b"data: [DONE]\n"]):
            with self.subTest(events=events), self.assertRaises(RuntimeError):
                bench.read_stream(events, 0, threading.Event())
        stop = threading.Event()
        stop.set()
        with self.assertRaisesRegex(RuntimeError, "fault"):
            bench.read_stream([b"data: [DONE]\n"], 0, stop)

    def test_metrics_fail_closed(self):
        initial = {
            "muse_engine_alive": 1,
            "ecc_ce": 4,
            "muse_subprocess_restarts_total": 1,
        }
        self.assertIsNone(bench.fault(initial, initial))
        self.assertTrue(bench.fault(initial, {}))
        for key in ("ecc_ce", "ecc_ue", "muse_subprocess_restarts_total"):
            self.assertIn(key, bench.fault(initial, {**initial, key: 5}))

    def test_log_correlation(self):
        requests = {"A": {}, "B": {}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "log"
            old = (
                json.dumps(
                    {"request_id": "B", "event": "request_end", "decode_tok_s": 42}
                )
                + "\n"
            )
            path.write_text(
                old
                + "\n".join(
                    json.dumps(obj)
                    for obj in (
                        {
                            "event": "first_token",
                            "request_id": "A",
                            "time": "01",
                            "elapsed_ms": 12,
                        },
                        {
                            "event": "first_token",
                            "request_id": "B",
                            "time": "02",
                            "elapsed_ms": 34,
                        },
                        {
                            "event": "request_end",
                            "request_id": "A",
                            "time": "03",
                            "queue_ms": 2,
                            "workspace_id": "secret",
                        },
                        {
                            "event": "request_end",
                            "request_id": "other",
                            "time": "04",
                            "queue_ms": 88,
                        },
                        {
                            "event": "request_end",
                            "request_id": "B",
                            "time": "05",
                            "queue_ms": 3,
                        },
                    )
                )
            )
            self.assertEqual(bench.merge_log(path, len(old), requests), 2)
        self.assertEqual(requests["A"], {"queued_to_first_token_ms": 12, "queue_ms": 2})
        self.assertEqual(requests["B"], {"queued_to_first_token_ms": 34, "queue_ms": 3})

    def test_sysfs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ras = root / "ras"
            ras.mkdir()
            (ras / "gfx_err_count").write_text("ue: 0\nce: 0\n")
            (ras / "umc_err_count").write_text("ue: 1\nce: 2\n")
            (root / "mem_info_vram_used").write_text("1048576")
            (root / "pcie_bw").write_text("123 456 256")
            sample = bench.telemetry(root, 0)
            self.assertEqual(sample["vram_mib"], 1)
            self.assertEqual(sample["ecc_ce"], 2)
            self.assertEqual(sample["ecc_ue"], 1)
            self.assertEqual(sample["pcie_rx_packets"], 456)

    def test_percentiles(self):
        self.assertEqual(bench.percentiles([]), {})
        self.assertEqual(bench.percentiles([9, 10]), {"p50": 9.5, "n": 2})
        self.assertEqual(
            bench.percentiles(range(1, 101)),
            {"p50": 50.5, "p95": 95, "p99": 99, "n": 100},
        )

    def test_pi_uses_local_provider(self):
        cmd = bench.pi_command("tiny task")
        self.assertEqual(cmd[cmd.index("--provider") + 1], "muse")
        self.assertEqual(cmd[cmd.index("--model") + 1], bench.MODEL)
        self.assertIn("--no-tools", cmd)
        self.assertIn("--no-mcp", cmd)

    def test_dflash_and_overlap_require_engine_evidence(self):
        args = bench.parse_args(
            ["--log", "test.jsonl", "--require-overlap", "3", "--require-dflash"]
        )
        group = {
            "clients": 3,
            "rows": [{"dflash_cycles": 5} for _ in range(3)],
            "max_overlapping_streams": 3,
        }
        self.assertIsNone(bench.check_group(group, args))
        group["max_overlapping_streams"] = 2
        self.assertIn("overlapping", bench.check_group(group, args))
        group["max_overlapping_streams"] = None
        self.assertIn("overlapping", bench.check_group(group, args))
        group["rows"][2].clear()
        self.assertIn("DFlash", bench.check_group(group, args))

    def test_stream_overlap_alone_does_not_prove_target_batching(self):
        args = bench.parse_args(
            ["--log", "events.jsonl", "--clients", "1,3", "--require-batch-width", "3"]
        )
        rows = [{"target_passes_b2": 10} for _ in range(3)]
        group = {"clients": 3, "rows": rows, "max_overlapping_streams": 3}
        self.assertIn("target batch", bench.check_group(group, args))
        rows[0]["target_passes_b3"] = 7
        self.assertIn("target batch", bench.check_group(group, args))
        for row in rows:
            row["target_passes_b3"] = 7
        self.assertIsNone(bench.check_group(group, args))
        self.assertIsNone(bench.check_group({"clients": 1, "rows": [{}]}, args))

    def test_cli_reports_anonymous_groups_and_excludes_warmup(self):
        def fake_sample(*args):
            return {"muse_engine_alive": 1}

        def fake_group(args, n, *unused):
            return {
                "clients": n,
                "workload": "http",
                "completion_tok_s": 60.0,
                "rows": [{"wall_ms": 500} for _ in range(n)],
            }

        engine = {
            "alive": True,
            "busy": False,
            "queued_requests": 0,
            "pid": 1234,
            "batch_slots": 3,
            "workspace": "private",
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "result.json"
            with (
                patch.object(bench, "health", return_value=engine),
                patch.object(bench, "sample", side_effect=fake_sample),
                patch.object(bench, "run_group", side_effect=fake_group),
            ):
                self.assertEqual(
                    bench.main(
                        [
                            "--warmup",
                            "2",
                            "--repeat",
                            "3",
                            "--clients",
                            "1,3",
                            "--output",
                            str(out),
                        ]
                    ),
                    0,
                )
            report = json.loads(out.read_text())
            self.assertEqual(report["slots"], 3)
            self.assertEqual(len(report["groups"]), 10)
            self.assertEqual(report["summary"]["3"]["wall_ms"]["n"], 9)
            self.assertNotIn("private", out.read_text())
