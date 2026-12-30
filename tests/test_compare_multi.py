import unittest

from tools.compare_multi import compare


def run(slots, clients, queue, throughput):
    row = dict.fromkeys(
        (
            "dflash_cycles",
            "completion_tokens",
            "queued_to_first_token_ms",
            "wall_ms",
            "cached_tokens",
            "decode_tok_s",
            "peak_vram_mib",
        ),
        1,
    )
    row.update(prompt_tokens=8240, queue_ms=queue)
    group = {
        "clients": clients,
        "warmup": False,
        "workload": "http",
        "rows": [row.copy() for _ in range(clients)],
        "max_overlapping_streams": slots,
        "completion_tok_s": throughput,
    }
    return {
        "slots": slots,
        "groups": [group],
        "errors": [],
        "engine": {},
        "cold": False,
        "max_tokens": 128,
    }


class ComparisonTest(unittest.TestCase):
    def test_queue_gate(self):
        base = run(1, 8, 1000, 40)
        self.assertTrue(compare(base, run(3, 8, 270, 45))[8]["queue_gate"])
        self.assertFalse(compare(base, run(3, 8, 400, 55))[8]["queue_gate"])

    def test_throughput_gate_and_warmup(self):
        base, candidate = run(1, 3, 1000, 40), run(3, 3, 10, 49)
        for report in [base, candidate]:
            report["groups"].insert(
                0, dict(report["groups"][0], warmup=True, completion_tok_s=2)
            )
        data = compare(base, candidate)[3]
        self.assertTrue(data["throughput_gate"])
        self.assertEqual(data["throughput_ratio"], 1.225)
        self.assertEqual(data["multi"]["requests"], 3)

    def test_single_session_gate(self):
        base = run(1, 1, 1000, 40)
        candidate = run(3, 1, 10, 38)
        candidate["groups"][0]["max_overlapping_streams"] = 1
        self.assertTrue(compare(base, candidate)[1]["single_session_gate"])
        candidate = run(3, 1, 10, 37)
        candidate["groups"][0]["max_overlapping_streams"] = 1
        self.assertFalse(compare(base, candidate)[1]["single_session_gate"])
        self.assertIsNone(compare(run(1, 3, 1000, 40), run(3, 3, 10, 50))[3]["single_session_gate"])

    def test_evidence_required(self):
        base = run(1, 3, 1000, 40)
        for key in ["completion_tokens", "prompt_tokens", "dflash_cycles"]:
            candidate = run(3, 3, 10, 50)
            candidate["groups"][0]["rows"][1][key] = 0
            with self.assertRaises(ValueError):
                compare(base, candidate)
        candidate = run(3, 3, 10, 50)
        candidate["groups"][0]["max_overlapping_streams"] = 2
        with self.assertRaises(ValueError):
            compare(base, candidate)
