import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import bench_longctx as bench
from tools import bench_probe_ab as probe


class LongContextTest(unittest.TestCase):
    def test_real_prompt_must_cover_append(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompt.json"
            path.write_text(json.dumps({"ids": [200000, 5, 9]}))
            self.assertEqual(bench.load_ids(path, 2), [200000, 5])
            with self.assertRaises(ValueError):
                bench.load_ids(path, 4)
            path.write_text("[200000, -5]")
            with self.assertRaises(ValueError):
                bench.load_ids(path, 2)

    def test_cold_append_alternation_and_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            new = Path(tmp) / "new"
            output = Path(tmp) / "out.json"
            for path in [base, new]:
                path.write_text(path.name)
            calls = []

            def fake(cmd, lengths, runs, tokens, ids, append):
                self.assertNotIn("--adaptive-split-k", cmd)
                self.assertEqual(cmd[cmd.index("--chunk") + 1], "1024")
                self.assertEqual(len(ids), 4128)
                tag = Path(cmd[0]).name
                calls.append(tag)
                return [
                    {
                        "length": 4096,
                        "phase": phase,
                        "ids_sha": tag if n else "equal",
                        "prefill_tok_s": 100,
                        "decode_tok_s": 10,
                        "wall_ms": 20,
                        "ttft_ms": 10,
                        "peak_vram_mib": 16000,
                        "prefill_tokens_run": n,
                    }
                    for n, phase in [(0, "cold"), (append, "append")]
                ]

            argv = [
                "bench",
                "--binary",
                str(new),
                "--base",
                str(base),
                "--lengths",
                "4096",
                "--chunk",
                "1024",
                "--schedule",
                "fixed",
                "--append",
                "32",
                "--out",
                str(output),
            ]
            with patch("sys.argv", argv), patch.object(bench, "run", fake), patch("builtins.print"):
                bench.main()
            report = json.loads(output.read_text())
            self.assertEqual(calls, ["base", "new", "new", "base"])
            self.assertFalse(report["greedy_exact"])
            self.assertEqual(report["summary"]["4096-append-new"]["prefill_tokens_run_median"], 32)
            self.assertNotEqual(report["base_sha256"], report["binary_sha256"])

    def test_near_one_million_probe(self):
        with patch("subprocess.run") as run:
            run.return_value.stdout = '{"decode_tok_s": 15, "global_attn_us": 3500}'
            speed, raw = probe.probe("run", "model", 1048447, "tg", 128, 512, [])
            self.assertEqual(speed, 15)
            self.assertEqual(raw[0]["global_attn_us"], 3500)
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--capacity") + 1], "1048576")

    def test_cache_replay_reuses_edited_prompt_without_mutating_input(self):
        ids = list(range(35))
        rows = list(bench.requests(ids, 32, 8, 3, True))
        self.assertEqual([row[0] for row in rows], ["cold", "append", "edit", "switch", "restore"])
        self.assertEqual([row[3] for row in rows], ["a", "a", "a", "b", "a"])
        self.assertEqual([row[4] for row in rows], [True, False, False, True, False])
        self.assertEqual(rows[0][2], 1)
        self.assertEqual(rows[1][1], ids)
        self.assertEqual(rows[2][1], ids[:-1] + [35])
        self.assertEqual(rows[2][1], rows[4][1])
        self.assertNotEqual(rows[3][1][0], ids[0])
        self.assertEqual(ids, list(range(35)))

    def test_independent_shift_flags_and_percentiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "engine"
            path.touch()
            out = Path(tmp) / "out"
            argv = [
                "bench",
                "--binary",
                str(path),
                "--base",
                str(path),
                "--lengths",
                "32",
                "--base-arg=--inv-shift",
                "--base-arg=8",
                "--new-arg=--inv-shift",
                "--new-arg=9",
                "--new-arg=--inv-compact",
                "--out",
                str(out),
            ]
            sample = {
                "length": 32,
                "phase": "cold",
                "ids_sha": "abc",
                "decode_p50_ms": 26,
                "decode_p95_ms": 30,
                "power_w": 175,
                "output_tok_j": 0.1,
            }
            with (
                patch("sys.argv", argv),
                patch.object(bench, "run", side_effect=lambda *a: [sample.copy()]) as run,
                patch("builtins.print"),
            ):
                bench.main()
            report = json.loads(out.read_text())
            base = report["base_command"]
            new = report["command"]
            self.assertEqual(base[-2:], ["--inv-shift", "8"])
            self.assertEqual(new[-3:], ["--inv-shift", "9", "--inv-compact"])
            self.assertEqual([call.args[0] for call in run.call_args_list], [base, new, new, base])
            self.assertTrue(report["greedy_exact"])
            self.assertEqual(report["summary"]["32-new"]["decode_p95_ms_median"], 30)
            self.assertEqual(report["summary"]["32-base"]["power_w_median"], 175)

    def test_invalid_context_and_flag_overrides_fail_before_launch(self):
        for args in (
            ["--cache-replay"],
            ["--base-arg=--inv-compact"],
            ["--new-arg=--capacity"],
            ["--schedule", "fixed", "--", "--inv-compact"],
            [
                "--lengths",
                "262016",
                "--tokens",
                "129",
                "--new-arg=--sparse-prefill",
                "--new-arg=adaptive",
            ],
        ):
            with (
                self.subTest(args=args),
                patch("sys.argv", ["bench", *args]),
                patch("sys.stderr"),
                self.assertRaises(SystemExit),
            ):
                bench.main()

    def test_probe_abba_flags(self):
        argv = [
            "bench",
            "--base",
            __file__,
            "--new",
            __file__,
            "--positions",
            "131072",
            "--rounds",
            "2",
            "--base-arg=--inv-shift",
            "--base-arg=8",
            "--new-arg=--inv-shift",
            "--new-arg=9",
        ]
        with (
            patch("sys.argv", argv),
            patch.object(probe, "probe", return_value=(34, [])) as run,
            patch("builtins.print"),
        ):
            probe.main()
        self.assertEqual([c.args[-1][-1] for c in run.call_args_list], ["8", "9", "9", "8"])
