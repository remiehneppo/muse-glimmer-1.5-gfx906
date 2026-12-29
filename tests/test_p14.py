import unittest
from importlib.util import find_spec
from pathlib import Path

from tools.bench_p14 import TASKS, benchmark_cases, prompts
from tools.model_dir import model_dir

TOKENIZER = model_dir() / "target/tokenizer.json"


class P14Tests(unittest.TestCase):
    class Tokenizer:
        def encode(self, text, add_special_tokens):
            self.ids = list(text.encode())
            return self

    def test_replay(self):
        cases = list(prompts(self.Tokenizer(), 8192, TASKS))
        self.assertEqual(len(cases), 6)
        self.assertEqual(len({digest for _, _, digest in cases}), 6)
        self.assertTrue(all(len(ids) == 8192 for _, ids, _ in cases))
        self.assertEqual(cases, list(prompts(self.Tokenizer(), 8192, TASKS)))

    def test_changed_tokenizer_fails_before_benchmark(self):
        with self.assertRaisesRegex(ValueError, "prompt ID mismatch for complete at 8192"):
            benchmark_cases(self.Tokenizer(), 8192, ["complete"])

    @unittest.skipUnless(find_spec("tokenizers"), "requires tokenizers")
    @unittest.skipUnless(TOKENIZER.is_file(), "requires Meta tokenizer")
    def test_pinned_workloads(self):
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(TOKENIZER))
        for size in (8192, 32768, 65536, 131072):
            with self.subTest(size=size):
                cases = benchmark_cases(tokenizer, size, TASKS)
                self.assertEqual([task for task, _, _ in cases], list(TASKS))
                self.assertTrue(all(len(ids) == size for _, ids, _ in cases))

    def test_report_retains_cache_miss_and_separates_decode(self):
        import json
        from tempfile import TemporaryDirectory
        from tools.report_p14 import report

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name, rows in [
                ("edit-4096", [dict(case=0, ttft_ms=100),
                               dict(case=1, ttft_ms=102, budget_mib=512, cached_tokens=0)]),
                ("lookup-8192", [dict(workload="read", variant=mode, decode_tok_s=speed,
                                      task_ms=ms, peak_vram_mib=14000)
                                 for mode, speed, ms in [("target", 40, 100), ("lookup", 80, 95),
                                                        ("lookup", 80, 95), ("target", 40, 100)]])
            ]:
                (root / f"{name}.ok").touch()
                (root / f"{name}.jsonl").write_text(
                    "".join(json.dumps(dict(row, greedy_exact=True)) + "\n" for row in rows))
            edit, lookup = report(root)
            self.assertEqual(edit["saved_pct"], -2)
            self.assertEqual(lookup["saved_pct"], 5)
            self.assertEqual(lookup["decode_ratio"], 2)

    def test_speculative_probe_checks_suffix_and_every_output_id(self):
        from tools.probe_speculation import check_run

        row = dict(prompt_tokens=131072, synthetic_prefix_tokens=129024, prefill_tokens_run=2048,
                   generated_tokens=3, out_ids=[1, 2, 3])
        ids = check_run(row, 131072, 2048, None)
        self.assertEqual(ids, [1, 2, 3])
        for change in (dict(prefill_tokens_run=131072), dict(synthetic_prefix_tokens=0),
                       dict(prompt_tokens=262144), dict(out_ids=[1, 4, 3]),
                       dict(generated_tokens=2), dict(out_ids=[], generated_tokens=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_run({**row, **change}, 131072, 2048, ids)
