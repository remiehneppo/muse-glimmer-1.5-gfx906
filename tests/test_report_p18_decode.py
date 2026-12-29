import unittest

from tools.report_p18_decode import validate_abba


class DecodeReplayTest(unittest.TestCase):
    def setUp(self):
        self.data = {
            "greedy_exact": True,
            "rows": [
                {
                    "build": tag,
                    "phase": "cold",
                    "prompt_sha256": "prompt",
                    "ids_sha": "out",
                    "prefill_tokens_run": 2048,
                    "generated_tokens": 129,
                    "decode_p50_ms": 23,
                    "decode_p95_ms": 24,
                    "decode_tok_s": 42,
                    "power_w": 175,
                    "graph_captures": 1,
                    "graph_replays": 128,
                    "launches_per_decode_step": 1,
                }
                for tag in ("base", "new", "new", "base")
            ],
        }

    def test_graph_modes(self):
        ref = ("prompt", "out")
        self.assertEqual(validate_abba(self.data, ref)["new"]["decode_p50_ms"], 23)
        with self.assertRaises(ValueError):
            validate_abba(self.data, ref, True)
        for row in self.data["rows"][1:3]:
            row.update(graph_captures=0, graph_replays=0, launches_per_decode_step=629)
        validate_abba(self.data, ref, True)

    def test_invalid_replay(self):
        for key, value in (
            ("build", "new"),
            ("ids_sha", "other"),
            ("generated_tokens", 128),
            ("graph_replays", 127),
            ("decode_p95_ms", 22),
        ):
            with self.subTest(key=key):
                row = self.data["rows"][0]
                old = row[key]
                row[key] = value
                with self.assertRaises(ValueError):
                    validate_abba(self.data, ("prompt", "out"))
                row[key] = old
