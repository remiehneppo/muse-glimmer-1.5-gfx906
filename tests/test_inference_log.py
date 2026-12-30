import json
import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import inference_log
from tools.trace_summary import summarize


class InferenceLogTests(unittest.TestCase):
    def test_rotation_and_explicit_trace_with_warning_threshold(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(inference_log, "logger", logging.getLogger("test.inference")),
        ):
            path = Path(root) / "logs" / "events.jsonl"
            inference_log.configure_logging(path, "warning")
            handler = inference_log.logger.handlers[0]
            self.addCleanup(handler.close)
            handler.maxBytes = 1
            inference_log.event("queued")
            inference_log.event("layers", layers=[{"layer": 0, "gpu_us": 5}])
            inference_log.event("layers_aborted", submitted=7)
            handler.close()
            self.assertEqual(json.loads(path.read_text())["level"], "ERROR")
            prior = json.loads(Path(str(path) + ".1").read_text())
            self.assertEqual(prior["event"], "layers")
            self.assertEqual(prior["layers"][0]["gpu_us"], 5)

    def test_summary_keeps_request_phase_and_batch_separate(self):
        def line(rid, phase, rows, us):
            return json.dumps(
                {
                    "request_id": rid,
                    "phase": phase,
                    "rows": rows,
                    "event": "layers",
                    "layers": [{"layer": 2, "gpu_us": us}],
                }
            )

        lines = [
            line("a", "prefill", 512, 45),
            line("a", "prefill", 1, 20),
            line("a", "decode", 1, 10),
            line("a", "decode", 1, 4),
            line("b", "decode", 1, 200),
            '{"partial":',
        ]
        self.assertEqual(len(summarize(lines)), 3)
        self.assertEqual(summarize(lines, "a", "decode"), [("decode", 1, 2, 2, 7, 10)])

    def test_json_formatter_non_dict_message(self):
        formatter = inference_log.JsonFormatter()
        record = logging.LogRecord(
            "muse", logging.INFO, __file__, 1, "hello %s", ("world",), None
        )
        parsed = json.loads(formatter.format(record))
        self.assertEqual(parsed["level"], "INFO")
        self.assertEqual(parsed["message"], "hello world")
