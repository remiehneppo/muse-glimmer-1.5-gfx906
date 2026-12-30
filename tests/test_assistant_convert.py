"""Tests for P5-01 assistant compatibility validation and mismatch rejection."""

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.container import write
from tools.convert_assistant import (
    AssistantSafetensors,
    NUM_LAYERS,
    REVISION,
    chunks,
    plan,
    validate_config,
    verify_container_bytes,
)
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


def _w4_prefixes():
    return (
        ["fc"]
        + [
            f"layers.{i}.self_attn.{p}"
            for i in range(NUM_LAYERS)
            for p in ("q_proj", "k_proj", "v_proj", "o_proj")
        ]
        + [
            f"layers.{i}.mlp.{p}"
            for i in range(NUM_LAYERS)
            for p in ("gate_proj", "up_proj", "down_proj")
        ]
    )


def _build_safetensors(path, *, mutate=None, header_override=None):
    entries = {}
    for idx, prefix in enumerate(_w4_prefixes()):
        entries[f"{prefix}.weight_packed"] = {
            "dtype": "U8",
            "shape": [2, 128],
            "data": bytearray(
                np.full((2, 128), idx % 251, dtype=np.uint8).tobytes()
            ),
        }
        entries[f"{prefix}.weight_scale"] = {
            "dtype": "F16",
            "shape": [2, 1],
            "data": bytearray(
                np.full((2, 1), 1.0, dtype=np.float16).tobytes()
            ),
        }
        entries[f"{prefix}.weight_offset"] = {
            "dtype": "F16",
            "shape": [2, 1],
            "data": bytearray(
                np.full((2, 1), 0.0, dtype=np.float16).tobytes()
            ),
        }
    for k in range(45):
        entries[f"norm_{k}.weight"] = {
            "dtype": "BF16",
            "shape": [4],
            "data": bytearray(
                np.full((4,), 0x3F80, dtype=np.uint16).tobytes()
            ),
        }
    if mutate is not None:
        mutate(entries)
    header = {}
    offset = 0
    for name, entry in entries.items():
        header[name] = {
            "dtype": entry["dtype"],
            "shape": list(entry["shape"]),
            "data_offsets": [offset, offset + len(entry["data"])],
        }
        offset += len(entry["data"])
    if header_override is not None:
        header_override(header)
    hdr_bytes = json.dumps(header).encode("utf-8")
    payload = b"".join(bytes(entry["data"]) for entry in entries.values())
    Path(path).write_bytes(
        struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + payload
    )


def _write_duplicate_header(path):
    hdr_text = (
        '{"fc.weight_packed": {"dtype": "U8", "shape": [1], '
        '"data_offsets": [0, 1]}, '
        '"fc.weight_packed": {"dtype": "U8", "shape": [1], '
        '"data_offsets": [1, 2]}}'
    )
    hdr_bytes = hdr_text.encode("utf-8")
    Path(path).write_bytes(
        struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"\x00\x01"
    )


def _build_and_write_container(st_path, out_path, mutate=None):
    _build_safetensors(st_path, mutate=mutate)
    st = AssistantSafetensors(st_path)
    specs, sources = plan(st)
    write(
        out_path,
        specs,
        lambda s: chunks(st, s, sources[s]),
        revision=REVISION,
    )
    return st, specs, sources


class AssistantOfflineConvertTest(unittest.TestCase):
    def test_safetensors_rejects_duplicate_keys_and_bad_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            dup_path = Path(tmp) / "dup.safetensors"
            _write_duplicate_header(dup_path)
            with self.assertRaises(ValueError):
                AssistantSafetensors(dup_path)

            cases = [
                (
                    "negative off0",
                    lambda h: h["fc.weight_packed"].__setitem__(
                        "data_offsets", [-1, 256]
                    ),
                ),
                (
                    "off0 > off1",
                    lambda h: h["fc.weight_packed"].__setitem__(
                        "data_offsets", [200, 100]
                    ),
                ),
                (
                    "off1 past EOF",
                    lambda h: h["fc.weight_packed"].__setitem__(
                        "data_offsets", [0, 99999]
                    ),
                ),
                (
                    "non-int off0",
                    lambda h: h["fc.weight_packed"].__setitem__(
                        "data_offsets", ["0", 256]
                    ),
                ),
                (
                    "non-positive shape dim",
                    lambda h: h["fc.weight_packed"].__setitem__(
                        "shape", [0, 128]
                    ),
                ),
            ]
            for index, (label, override) in enumerate(cases):
                with self.subTest(label=label):
                    path = Path(tmp) / f"bad{index}.safetensors"
                    _build_safetensors(path, header_override=override)
                    with self.assertRaises(ValueError):
                        with AssistantSafetensors(path) as st:
                            st.array("fc.weight_packed")

            good_path = Path(tmp) / "good.safetensors"
            _build_safetensors(good_path)
            with AssistantSafetensors(good_path) as st:
                for first, count in [(-1, 1), (0, 0), (0, -1), (1, 2), (2, 1)]:
                    with self.subTest(first=first, count=count):
                        with self.assertRaises(ValueError):
                            st.rows("fc.weight_packed", first, count)
                for bad_first in (True, 0.0, 1.5):
                    with self.subTest(first=bad_first):
                        with self.assertRaises(ValueError):
                            st.rows("fc.weight_packed", bad_first, 1)

    def test_plan_chunks_and_verify_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            st_path = Path(tmp) / "model.safetensors"
            _build_safetensors(st_path)
            with AssistantSafetensors(st_path) as st:
                specs, sources = plan(st)
                self.assertEqual(len(specs), 107)
                self.assertEqual(len(sources), 107)
                out = Path(tmp) / "assistant.mi50"
                write(
                    out,
                    specs,
                    lambda s: chunks(st, s, sources[s]),
                    revision=REVISION,
                )
                self.assertEqual(
                    verify_container_bytes(st, out, specs, sources), 107
                )

    def test_verify_detects_corruption_and_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            orig_path = tmp_dir / "orig.safetensors"
            _build_safetensors(orig_path)
            with AssistantSafetensors(orig_path) as orig_st:

                def flip_fc_packed(entries):
                    entries["fc.weight_packed"]["data"][0] ^= 1

                mod_st, specs, sources = _build_and_write_container(
                    tmp_dir / "mod.safetensors",
                    tmp_dir / "mod.mi50",
                    mutate=flip_fc_packed,
                )
                mod_st.close()
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    verify_container_bytes(
                        orig_st, tmp_dir / "mod.mi50", specs, sources
                    )

        with tempfile.TemporaryDirectory() as tmp:

            def zero_scale(entries):
                entries["fc.weight_scale"]["data"] = bytearray(
                    np.full((2, 1), 0.0, dtype=np.float16).tobytes()
                )

            _result = _build_and_write_container(
                Path(tmp) / "model.safetensors",
                Path(tmp) / "out.mi50",
                mutate=zero_scale,
            )
            st, specs, sources = _result
            with st:
                with self.assertRaises(ValueError):
                    verify_container_bytes(
                        st, Path(tmp) / "out.mi50", specs, sources
                    )

        with tempfile.TemporaryDirectory() as tmp:

            def nan_offset(entries):
                entries["fc.weight_offset"]["data"] = bytearray(
                    np.full((2, 1), np.nan, dtype=np.float16).tobytes()
                )

            _result = _build_and_write_container(
                Path(tmp) / "model.safetensors",
                Path(tmp) / "out.mi50",
                mutate=nan_offset,
            )
            st, specs, sources = _result
            with st:
                with self.assertRaises(ValueError):
                    verify_container_bytes(
                        st, Path(tmp) / "out.mi50", specs, sources
                    )

        with tempfile.TemporaryDirectory() as tmp:

            def nan_bf16(entries):
                entries["norm_0.weight"]["data"] = bytearray(
                    np.full((4,), 0x7FC0, dtype=np.uint16).tobytes()
                )

            _result = _build_and_write_container(
                Path(tmp) / "model.safetensors",
                Path(tmp) / "out.mi50",
                mutate=nan_bf16,
            )
            st, specs, sources = _result
            with st:
                with self.assertRaises(ValueError):
                    verify_container_bytes(
                        st, Path(tmp) / "out.mi50", specs, sources
                    )


if __name__ == "__main__":
    unittest.main()
