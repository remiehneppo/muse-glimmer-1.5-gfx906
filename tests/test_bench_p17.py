import io
import json
import unittest
from types import SimpleNamespace

from tools.bench_p17 import request


class StreamingReplay(unittest.TestCase):
    def replay(self, events):
        proc = SimpleNamespace(
            stdin=io.StringIO(),
            stdout=io.StringIO("".join(json.dumps(e) + "\n" for e in events)),
        )
        result = request(proc, [5, 6], 2, "a")
        req = json.loads(proc.stdin.getvalue())
        self.assertTrue(req["stream"] and req["reset"])
        self.assertEqual(req["temp"], 0)
        return result

    def test_stream(self):
        events = [{"request_id": "a", "token": t} for t in (0, 10)]
        final = {
            "request_id": "a",
            "generated_tokens": 2,
            "prefill_tokens_run": 2,
            "out_ids": [0, 10],
        }
        self.assertEqual(self.replay([*events, final])["out_ids"], [0, 10])
        for change in (
            {"generated_tokens": 1},
            {"out_ids": [10, 0]},
            {"prefill_tokens_run": 1},
            {"request_id": "b"},
            {"error": "failure"},
        ):
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                self.replay([*events, final | change])

    def test_premature_exit(self):
        with self.assertRaises(RuntimeError):
            self.replay([{"request_id": "a", "token": 0}])


class SparseCalibration(unittest.TestCase):
    def test_threshold_and_mask_are_frozen(self):
        from tools.p17_calibrate import LAYERS, calibrate, parse

        lines = [
            f"sparse_audit 32256 {layer} {r} {k} 0.001 0.9"
            for layer in LAYERS
            for r in (1, 2, 4)
            for k in (128, 192, 256)
        ]
        _, train = parse(lines)
        val = train.copy()
        train[1, 128, 7] = {"rel_l2": 0.1, "mass": 0.8}
        val[1, 128, 3] = {"rel_l2": 0.2, "mass": 0.8}
        val[1, 128, 11] = {"rel_l2": 0.3, "mass": 0.85}
        result = calibrate(train, val, 0.01)[0]
        self.assertEqual(result["dense_mask"], "0x2")
        self.assertEqual(result["threshold"], 0.8)
        self.assertEqual(result["dynamic_misses"], [11])
        self.assertEqual(result["frozen_misses"], [3, 11])
        for broken in [
            lines[:-1],
            lines + lines[:1],
            [lines[0].replace("0.001", "nan"), *lines[1:]],
        ]:
            with self.assertRaises(ValueError):
                parse(broken)


class IntegrationTest(unittest.TestCase):
    def setUp(self):
        from tools.p17_integration import ORDER

        self.rows = [
            {
                "variant": variant,
                "prompt_tokens": 32768,
                "prefill_tokens_run": 32768,
                "prompt_sha256": "prompt",
                "ids_sha": "same",
                "dflash": variant == "fusion_dflash",
                "dflash_skipped_prefill_tokens": 30720
                if variant == "fusion_dflash"
                else 0,
                "n_out": 129,
                "task_ms": elapsed,
                "ttft_ms": 90,
                "decode_tok_s": 40,
                "decode_p50_ms": 25,
                "decode_p95_ms": 27,
                "peak_vram_mib": 15000,
            }
            for variant, elapsed in zip(ORDER, (99, 91, 89, 101), strict=True)
        ]

    def test_abba_medians(self):
        from tools.p17_integration import compare

        self.assertEqual(
            compare(self.rows, 129)["task_ms"],
            {"target": 100, "fusion_dflash": 90, "change_pct": -10},
        )

    def test_invalid_replay(self):
        from tools.p17_integration import compare

        with self.assertRaises(ValueError):
            compare(self.rows[:-1], 129)
        for key, value in (
            ("prompt_sha256", "wrong"),
            ("ids_sha", "different"),
            ("n_out", 128),
            ("prefill_tokens_run", 1024),
            ("dflash", False),
            ("dflash_skipped_prefill_tokens", 0),
            ("variant", "target"),
            ("task_ms", 0),
            ("ttft_ms", float("nan")),
        ):
            rows = self.rows.copy()
            rows[1] = rows[1] | {key: value}
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(rows, 129)

    def test_individual_regressions(self):
        from tools.p17_integration import DOMAINS, assess

        prompts = {
            name: {
                "steps": 32,
                "mean_kl": 0.05,
                "ppl_delta_pct": -2,
                "top1_match_rate": 1,
                "first_greedy_divergence": None,
            }
            for name in DOMAINS
        }
        base = {
            k: {"change_pct": 0}
            for k in ("task_ms", "ttft_ms", "first_event_ms", "decode_tok_s")
        }
        table = {"chat": base, "tool": base | {"ttft_ms": {"change_pct": 2}}}
        self.assertTrue(all(assess(prompts, table).values()))
        table["tool"]["ttft_ms"]["change_pct"] = 2.1
        prompts["cpp"]["top1_match_rate"] = 0.98
        result = assess(prompts, table)
        self.assertFalse(result["short_ttft"])
        self.assertFalse(result["quality"])
        self.assertTrue(result["short_task_time"])
