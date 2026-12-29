import unittest

from tools.bench_longctx import digest, requests
from tools.report_p19_tail import validate


class TailTest(unittest.TestCase):
    def test_replay_checks(self):
        ids = list(range(4096))
        data = {
            "base_command": ["old"],
            "command": ["new", "--kv-cache-tail-checkpoint"],
            "greedy_exact": True,
            "restore_exact": True,
            "rows": [],
        }
        for i, tag in enumerate(("base", "new", "new", "base")):
            for phase, tokens, count, _, _ in requests(ids, 512, 17, 2560, True):
                hit = {
                    "append": 512,
                    "edit": 2560 if tag == "new" else 512,
                    "restore": 3072,
                }.get(phase, 0)
                data["rows"].append(
                    {
                        "build": tag,
                        "run": i // 2,
                        "phase": phase,
                        "prompt_sha256": digest(tokens),
                        "cached_tokens": hit,
                        "prefill_tokens_run": len(tokens) - hit,
                        "generated_tokens": count,
                        "ids_sha": digest(tokens),
                        "vram_cache_bytes": 100,
                        "task_ms": 100,
                        "ttft_ms": 10,
                    }
                )
        self.assertEqual(validate(data, ids, False)["new"]["total_ms"], 500)
        for key, value in (
            ("cached_tokens", 512),
            ("ids_sha", "changed"),
            ("vram_cache_bytes", 2 << 30),
        ):
            with self.subTest(key=key):
                row = data["rows"][7]
                old = row[key]
                row[key] = value
                with self.assertRaises(ValueError):
                    validate(data, ids, False)
                row[key] = old
