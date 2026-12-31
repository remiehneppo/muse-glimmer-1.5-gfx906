import io
import os
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from tools import model_dir as md


class ModelDirTests(unittest.TestCase):
    def test_model_dir_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path.cwd()
            root = Path(tmp)
            (root / ".local").mkdir()
            (root / ".local/model-dir").write_text("/custom/from-file\n", encoding="utf-8")
            try:
                os.chdir(root)
                with mock.patch.dict(os.environ, {}, clear=True):
                    self.assertEqual(md.model_dir(), Path("/custom/from-file"))
                with mock.patch.dict(os.environ, {"MUSE_MODEL_DIR": "/custom/from-env"}, clear=True):
                    self.assertEqual(md.model_dir(), Path("/custom/from-env"))
                (root / ".local/model-dir").unlink()
                with mock.patch.dict(os.environ, {}, clear=True):
                    self.assertEqual(md.model_dir(), Path(".local"))
            finally:
                os.chdir(cwd)

    def test_parse_hf_repo_valid_and_invalid(self):
        self.assertEqual(
            md.parse_hf_repo("tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50"),
            ("tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50", None),
        )
        self.assertEqual(
            md.parse_hf_repo("hf://tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50@main"),
            ("tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50", "main"),
        )
        self.assertEqual(
            md.parse_hf_repo("user/repo@refs/heads/v1.0"),
            ("user/repo", "refs/heads/v1.0"),
        )
        for bad in (
            "",
            "only-repo",
            "a/b/c",
            "user/../repo",
            "user/repo@../bad",
            "user/repo@/leading",
            "user/repo@trailing/",
            "user/repo@a@b",
            "user/repo@",
        ):
            with self.subTest(spec=bad):
                with self.assertRaises(ValueError):
                    md.parse_hf_repo(bad)

    def test_hf_allow_patterns(self):
        full = md.hf_allow_patterns()
        self.assertIn("glimmer-target.mi50", full)
        self.assertIn("glimmer-assistant.mi50", full)
        self.assertIn("assistant/*.json", full)
        self.assertIn("glimmer-vision.mi50", full)
        target_only = md.hf_allow_patterns(include_assistant=False, include_vision=False)
        self.assertIn("glimmer-target.mi50", target_only)
        self.assertNotIn("glimmer-assistant.mi50", target_only)
        self.assertNotIn("assistant/*.json", target_only)
        self.assertNotIn("glimmer-vision.mi50", target_only)

    def test_resolve_local_dir_nested_and_flat_and_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Nested layout
            nested = root / "nested"
            (nested / "target").mkdir(parents=True)
            (nested / "glimmer-target.mi50").touch()
            (nested / "target/tokenizer.json").touch()
            (nested / "target/chat_template.jinja").touch()
            r_nested = md.resolve_model_paths(model=nested)
            self.assertEqual(r_nested.root, nested)
            self.assertEqual(r_nested.model, nested / "glimmer-target.mi50")
            self.assertEqual(r_nested.tokenizer, nested / "target/tokenizer.json")
            self.assertEqual(r_nested.chat_template, nested / "target/chat_template.jinja")
            self.assertEqual(r_nested.adapters_dir, nested / "adapters")

            # Explicit .mi50 file with flat sibling tokenizer/template
            flat = root / "flat"
            flat.mkdir()
            model_file = flat / "custom.mi50"
            model_file.touch()
            (flat / "tokenizer.json").touch()
            (flat / "chat_template.jinja").touch()
            r_file = md.resolve_model_paths(model=model_file)
            self.assertEqual(r_file.root, flat)
            self.assertEqual(r_file.model, model_file)
            self.assertEqual(r_file.tokenizer, flat / "tokenizer.json")
            self.assertEqual(r_file.chat_template, flat / "chat_template.jinja")

            # Non-existent dir path (no .mi50 suffix) is treated as dir
            missing_dir = root / "future-dir"
            r_missing = md.resolve_model_paths(model=missing_dir)
            self.assertEqual(r_missing.root, missing_dir)
            self.assertEqual(r_missing.model, missing_dir / "glimmer-target.mi50")

    def test_resolve_mutual_exclusivity(self):
        with self.assertRaisesRegex(ValueError, "not both"):
            md.resolve_model_paths(model="/tmp/a", hf_repo="user/repo")

    def test_resolve_hf_repo_downloads_via_snapshot_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_snap = Path(tmp) / "snap"
            (fake_snap / "target").mkdir(parents=True)
            (fake_snap / "glimmer-target.mi50").touch()
            (fake_snap / "target/tokenizer.json").touch()
            (fake_snap / "target/chat_template.jinja").touch()

            def fake_download(**kwargs):
                print("noisy progress line")  # must be redirected to stderr
                self.assertEqual(kwargs["repo_id"], "tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50")
                self.assertEqual(kwargs["revision"], "main")
                self.assertIn("glimmer-target.mi50", kwargs["allow_patterns"])
                self.assertNotIn("glimmer-vision.mi50", kwargs["allow_patterns"])
                self.assertIn("glimmer-assistant.mi50", kwargs["allow_patterns"])
                return str(fake_snap)

            captured = io.StringIO()
            fake_hub = types.SimpleNamespace(snapshot_download=fake_download)
            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
                with redirect_stdout(captured):
                    resolved = md.resolve_model_paths(
                        hf_repo="hf://tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50@main",
                        include_assistant=True,
                        include_vision=False,
                    )
            self.assertEqual(captured.getvalue(), "")
            self.assertEqual(resolved.root, fake_snap)
            self.assertEqual(resolved.model, fake_snap / "glimmer-target.mi50")
            self.assertEqual(resolved.hf_repo, "tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50@main")

    def test_model_dir_cli_behavior(self):
        res_default = subprocess.run(
            [sys.executable, "tools/model_dir.py"],
            env={**os.environ, "MUSE_MODEL_DIR": "/tmp/example-dir"},
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(res_default.stdout.strip(), "/tmp/example-dir")

        res_bad = subprocess.run(
            [sys.executable, "tools/model_dir.py", "-m", "/tmp/a", "-hf", "user/repo"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(res_bad.returncode, 0)
        self.assertIn("not both", res_bad.stderr)

    def test_server_and_chat_cli_model_flags(self):
        try:
            from tools import chat, server
        except ImportError as exc:
            self.skipTest(f"server/chat deps not installed: {exc}")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "target").mkdir()
            (root / "glimmer-target.mi50").touch()
            (root / "target/tokenizer.json").touch()
            (root / "target/chat_template.jinja").touch()

            s_args = server.make_arg_parser().parse_args(["-m", str(root)])
            s_res = server.resolve_cli_model_paths(s_args)
            self.assertEqual(s_res.model, root / "glimmer-target.mi50")
            self.assertEqual(s_res.tokenizer, root / "target/tokenizer.json")
            self.assertEqual(s_res.chat_template, root / "target/chat_template.jinja")
            self.assertEqual(s_res.adapters_dir, root / "adapters")

            c_args = chat.build_parser().parse_args(["-m", str(root), "hi"])
            c_res = chat.resolve_cli_model_paths(c_args)
            self.assertEqual(c_res.model, root / "glimmer-target.mi50")
            self.assertEqual(c_res.tokenizer, root / "target/tokenizer.json")

            with mock.patch("tools.model_dir.download_hf_model", return_value=root) as dl:
                s_hf = server.make_arg_parser().parse_args(
                    ["-hf", "tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50"]
                )
                self.assertEqual(server.resolve_cli_model_paths(s_hf).root, root)
                dl.assert_called_once()
                self.assertFalse(dl.call_args.kwargs["include_assistant"])
                self.assertFalse(dl.call_args.kwargs["include_vision"])

            with mock.patch("tools.model_dir.download_hf_model", return_value=root) as dl:
                c_hf = chat.build_parser().parse_args(
                    ["-hf", "tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50", "hello"]
                )
                self.assertEqual(chat.resolve_cli_model_paths(c_hf).root, root)
                dl.assert_called_once()
                self.assertFalse(dl.call_args.kwargs["include_assistant"])
                self.assertFalse(dl.call_args.kwargs["include_vision"])
