import hashlib
import io
import os
import subprocess
import sys
import tempfile
import types
import unittest
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from tools import model_dir as md


class ModelDirTests(unittest.TestCase):
    def test_model_dir_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path.cwd()
            root = Path(tmp)
            other = root / "other-cwd"
            other.mkdir()
            (root / ".local").mkdir()
            (root / ".local/model-dir").write_text("/custom/from-file\n", encoding="utf-8")
            try:
                os.chdir(other)
                with mock.patch.dict(os.environ, {}, clear=True):
                    self.assertEqual(md.model_dir(base_dir=root), Path("/custom/from-file"))
                    # Anchored to REPO_ROOT even when called from another cwd
                    self.assertEqual(md.model_dir(), md.model_dir(base_dir=md.REPO_ROOT))
                with mock.patch.dict(os.environ, {"MUSE_MODEL_DIR": "/custom/from-env"}, clear=True):
                    self.assertEqual(md.model_dir(base_dir=root), Path("/custom/from-env"))
                (root / ".local/model-dir").unlink()
                with mock.patch.dict(os.environ, {}, clear=True):
                    self.assertEqual(md.model_dir(base_dir=root), root / ".local")
            finally:
                os.chdir(cwd)
        self.assertTrue(md.DEFAULT_BINARY.is_absolute())
        self.assertEqual(md.DEFAULT_BINARY, md.REPO_ROOT / "build-native-hip/muse-run")

    def test_parse_optional_auto_path(self):
        self.assertEqual(md.parse_optional_auto_path("auto"), "auto")
        self.assertEqual(md.parse_optional_auto_path(" AUTO "), "auto")
        self.assertEqual(md.parse_optional_auto_path("assistant.mi50"), Path("assistant.mi50"))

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
                s_hf_res = server.resolve_cli_model_paths(s_hf)
                self.assertEqual(s_hf_res.root, root)
                self.assertIsNone(s_hf_res.assistant)
                self.assertIsNone(s_hf_res.vision)
                dl.assert_called_once()
                self.assertFalse(dl.call_args.kwargs["include_assistant"])
                self.assertFalse(dl.call_args.kwargs["include_vision"])

            with mock.patch("tools.model_dir.download_hf_model", return_value=root) as dl:
                s_auto = server.make_arg_parser().parse_args(
                    [
                        "-hf",
                        "tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50",
                        "--assistant",
                        "auto",
                        "--vision",
                        "auto",
                    ]
                )
                s_auto_res = server.resolve_cli_model_paths(s_auto)
                self.assertEqual(s_auto_res.assistant, root / "glimmer-assistant.mi50")
                self.assertEqual(s_auto_res.vision, root / "glimmer-vision.mi50")
                dl.assert_called_once()
                self.assertTrue(dl.call_args.kwargs["include_assistant"])
                self.assertTrue(dl.call_args.kwargs["include_vision"])

            # Bare --assistant / --vision flags also resolve to auto
            s_bare = server.make_arg_parser().parse_args(["-m", str(root), "--assistant", "--vision"])
            s_bare_res = server.resolve_cli_model_paths(s_bare)
            self.assertEqual(s_bare_res.assistant, root / "glimmer-assistant.mi50")
            self.assertEqual(s_bare_res.vision, root / "glimmer-vision.mi50")

            with mock.patch("tools.model_dir.download_hf_model", return_value=root) as dl:
                c_hf = chat.build_parser().parse_args(
                    ["-hf", "tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50", "hello"]
                )
                self.assertEqual(chat.resolve_cli_model_paths(c_hf).root, root)
                dl.assert_called_once()
                self.assertFalse(dl.call_args.kwargs["include_assistant"])
                self.assertFalse(dl.call_args.kwargs["include_vision"])

            # server.resolve_cli_model_paths only calls ensure_adapter when --adapter is passed
            with mock.patch("tools.model_dir.ensure_adapter", return_value=root / "cache-adapters") as ea:
                server.resolve_cli_model_paths(server.make_arg_parser().parse_args(["-m", str(root)]))
                ea.assert_not_called()
                s_ad = server.resolve_cli_model_paths(
                    server.make_arg_parser().parse_args(["-m", str(root), "--adapter", "mrfakename"])
                )
                ea.assert_called_once()
                self.assertEqual(s_ad.adapters_dir, root / "cache-adapters")

    def test_ensure_adapter_local_download_corrupt_and_offline(self):
        payload = b"fake-lora-weights-12345"
        sha = hashlib.sha256(payload).hexdigest()
        fake_pins = {
            "mrfakename": {
                "repo": "mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF",
                "revision": "765cb7ae2727d12af19b7b1ab97ff3bab1cf8e64",
                "files": {
                    "abliteration-lora.gguf": {"bytes": len(payload), "sha256": sha}
                },
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local_dir = root / "local-adapters"
            cache_dir = root / "cache-adapters"
            with mock.patch.object(md, "load_adapter_pins", return_value=fake_pins):
                # Unknown adapter rejected
                with self.assertRaisesRegex(ValueError, "unknown adapter"):
                    md.ensure_adapter("nonexistent", local_dir, cache_root=cache_dir)

                # Missing locally + offline raises FileNotFoundError
                with mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("HF_HUB_OFFLINE", None)
                    with self.assertRaises(FileNotFoundError):
                        md.ensure_adapter("mrfakename", local_dir, cache_root=cache_dir, offline=True)

                # Local valid adapter returned directly without network
                ad_file = local_dir / "mrfakename" / "abliteration-lora.gguf"
                ad_file.parent.mkdir(parents=True)
                ad_file.write_bytes(payload)
                with mock.patch.object(urllib.request.OpenerDirector, "open") as opener_open:
                    got = md.ensure_adapter("mrfakename", local_dir, cache_root=cache_dir)
                    self.assertEqual(got, local_dir)
                    opener_open.assert_not_called()

                # Corrupt local file falls back to download into cache_dir
                ad_file.write_bytes(b"corrupt")

                class _FakeResp(io.BytesIO):
                    def __enter__(self):
                        return self
                    def __exit__(self, *args):
                        self.close()

                with mock.patch.object(
                    urllib.request.OpenerDirector, "open", return_value=_FakeResp(payload)
                ) as opener_open:
                    got = md.ensure_adapter("mrfakename", local_dir, cache_root=cache_dir)
                    self.assertEqual(got, cache_dir)
                    self.assertEqual((cache_dir / "mrfakename" / "abliteration-lora.gguf").read_bytes(), payload)
                    opener_open.assert_called_once()

                # Corrupted download fails SHA-256 and leaves no .part temp files
                bad_cache = root / "bad-cache"
                with mock.patch.object(
                    urllib.request.OpenerDirector, "open", return_value=_FakeResp(b"x" * len(payload))
                ):
                    with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                        md.ensure_adapter("mrfakename", root / "missing", cache_root=bad_cache)
                target_bad = bad_cache / "mrfakename"
                self.assertEqual(list(target_bad.glob("*.part")), [])
                self.assertFalse((target_bad / "abliteration-lora.gguf").exists())

                # CLI --adapter prints resolved adapters_dir on stdout
                with mock.patch.dict(os.environ, {"MUSE_ADAPTERS_CACHE": str(cache_dir)}):
                    captured = io.StringIO()
                    with redirect_stdout(captured):
                        rc = md.main(["--adapter", "mrfakename", "--adapters-dir", str(local_dir), "--local-files-only"])
                    self.assertEqual(rc, 0)
                    self.assertEqual(Path(captured.getvalue().strip()), cache_dir)

    def test_redirect_handler_strips_auth_cross_origin(self):
        handler = md._SameOriginAuthRedirectHandler()
        orig = urllib.request.Request(
            "https://huggingface.co/owner/repo/resolve/rev/file.gguf",
            headers={"Authorization": "Bearer secret-token", "Accept": "*/*"},
        )
        # Same-origin (including explicit default port 443) keeps Authorization
        same = handler.redirect_request(
            orig, None, 302, "Found", {}, "https://huggingface.co:443/other/path"
        )
        self.assertIsNotNone(same)
        self.assertEqual(same.get_header("Authorization"), "Bearer secret-token")

        # Cross-origin strips Authorization from both header maps
        cross = handler.redirect_request(
            orig, None, 302, "Found", {}, "https://cdn-lfs.hf.co/repos/abc/file.gguf"
        )
        self.assertIsNotNone(cross)
        self.assertIsNone(cross.get_header("Authorization"))
        self.assertFalse(any(k.lower() == "authorization" for k in cross.headers))
        self.assertFalse(any(k.lower() == "authorization" for k in cross.unredirected_hdrs))
