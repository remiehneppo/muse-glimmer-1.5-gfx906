import unittest

from tools import bench_p18_draft as draft


class DraftBenchTest(unittest.TestCase):
    def setUp(self):
        self.cases = {}
        self.rows = []
        for index, mode, split, task in draft.schedule():
            self.cases[split, task] = [1, 2]
            self.rows.append(
                {
                    "index": index,
                    "variant": mode,
                    "task": task,
                    "split": split,
                    "generated_tokens": 5,
                    "prefill_tokens_run": 2,
                    "prompt_sha256": draft.digest([1, 2]),
                    "output_sha256": draft.digest(list(range(5))),
                    "dflash": mode != "target",
                    "dflash_cycles": 1,
                    "block_cycles": {"4": 1},
                    "decode_ms": 40,
                    "task_ms": 60,
                    "ttft_ms": 20,
                    "decode_p95_ms": 12,
                    "draft_fwd_ms": 2,
                    "draft_head_ms": 1,
                    "draft_selector_ms": 1,
                    "verify_ms": 30,
                    "rollback_ms": 0,
                    "prefill_commit_ms": 3,
                    "decode_commit_ms": 2,
                }
            )

    def test_excludes_first_token(self):
        result = draft.summarize(self.rows, self.cases)
        self.assertEqual(result["holdout"]["cost"]["vi"]["decode_ms_per_token"], 10)
        self.assertNotIn("--profile-draft", draft.flags("adaptive"))
        self.assertIn("--profile-draft", draft.flags("timed"))
        self.assertEqual(len(self.rows), 51)
        self.assertNotIn("--profile-draft", draft.flags("fixed4"))
        self.assertEqual(list(result["followup"]), ["adaptive", "fixed4"])

    def test_reject_incomplete_or_corrupt_runs(self):
        for bad in (self.rows[:-1], self.rows[::-1]):
            with self.assertRaises(ValueError):
                draft.summarize(bad, self.cases)
        for key, value in (
            ("output_sha256", "changed"),
            ("prompt_sha256", "changed"),
            ("dflash_cycles", 3),
            ("verify_ms", float("nan")),
        ):
            rows = self.rows.copy()
            rows[6] = {**rows[6], key: value}
            with self.assertRaises(ValueError):
                draft.summarize(rows, self.cases)
