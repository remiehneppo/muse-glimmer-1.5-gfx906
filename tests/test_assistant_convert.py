"""Tests for P5-01 assistant compatibility validation and mismatch rejection."""

import json
import tempfile
import unittest
from pathlib import Path

from tools.convert_assistant import validate_config
from tools.model_dir import model_dir


class AssistantValidationTest(unittest.TestCase):
    ASSISTANT_DIR = model_dir() / "assistant"
    TARGET_CFG_PATH = model_dir() / "target/config.json"

    def setUp(self):
        if not (self.ASSISTANT_DIR / "config.json").exists():
            self.skipTest(f"missing assistant in {self.ASSISTANT_DIR}")
        if not self.TARGET_CFG_PATH.exists():
            self.skipTest(f"missing {self.TARGET_CFG_PATH}")
        self.target_cfg = json.loads(self.TARGET_CFG_PATH.read_text(encoding="utf-8"))

    def test_accepts_matching_target_config(self):
        cfg, quant_cfg = validate_config(self.ASSISTANT_DIR, self.target_cfg)
        self.assertEqual(cfg["vocab_size"], 202048)
        self.assertEqual(quant_cfg["target"], "Muse-Glimmer-1.5-30B-INT4")

    def test_rejects_mismatched_target_fields(self):
        for field, bad_val in (
            ("vocab_size", 128000),
            ("hidden_size", 4096),
            ("num_hidden_layers", 40),
        ):
            bad_cfg = json.loads(json.dumps(self.target_cfg))
            target_text = bad_cfg.get("text_config", bad_cfg)
            target_text[field] = bad_val
            with self.assertRaises(ValueError, msg=f"expected rejection for {field}"):
                validate_config(self.ASSISTANT_DIR, bad_cfg)

    def test_rejects_corrupted_target_layer_ids_or_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for fname in (
                "config.json",
                "packed_quant_config.json",
                "model.safetensors.index.json",
            ):
                (tmp_dir / fname).write_text(
                    (self.ASSISTANT_DIR / fname).read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
            (tmp_dir / "model.safetensors").symlink_to(
                (self.ASSISTANT_DIR / "model.safetensors").resolve()
            )
            bad = json.loads((tmp_dir / "config.json").read_text(encoding="utf-8"))
            bad["dflash_config"]["target_layer_ids"] = [0, 12, 24, 36, 48]
            (tmp_dir / "config.json").write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_config(tmp_dir, self.target_cfg)


if __name__ == "__main__":
    unittest.main()
