import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path


class LauncherTests(unittest.TestCase):
    def test_help_matches_launcher_options(self):
        script = Path("tools/serve.sh")
        source = script.read_text()
        cases = re.findall(r"^\s+(-[\w|-]+)\)(.*?);;", source, re.MULTILINE | re.DOTALL)
        expected = {
            name: "shift 2" in action
            for aliases, action in cases
            for name in aliases.split("|")
        }
        self.assertIn("--spec-draft-sampling", expected)
        outputs = []
        for flag in ("--help", "-h"):
            result = subprocess.run(
                ["bash", str(script), flag],
                env={"PATH": os.environ["PATH"], "MUSE_PYTHON": "/missing/python"},
                check=True,
                text=True,
                capture_output=True,
            )
            self.assertEqual(result.stderr, "")
            outputs.append(result.stdout)
        help_text, short_help = outputs
        self.assertEqual(help_text, short_help)
        entries = re.findall(
            r"^  (-[\w-]+(?:, -[\w-]+)*)(?: ([A-Z][\w|]*))?  +",
            help_text,
            re.MULTILINE,
        )
        documented = {
            name: bool(value) for aliases, value in entries for name in aliases.split(", ")
        }
        self.assertEqual(documented, expected)
        self.assertEqual(
            set(re.findall(r"MUSE_[A-Z_]+", help_text)),
            set(re.findall(r"\${(MUSE_[A-Z_]+)", source)) | {"MUSE_MODEL_DIR"},
        )

    def test_tailscale_auth_lora_and_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in ("adapters/mrfakename", "target"):
                (root / path).mkdir(parents=True)
            for path in (
                "target/tokenizer.json",
                "target/chat_template.jinja",
                "glimmer-target.mi50",
                "glimmer-assistant.mi50",
            ):
                (root / path).touch()
            for name, command in (
                ("tailscale", "echo 100.64.1.2"),
                ("awk", "echo 65536 6144"),
                ("python", 'if [ "${1:-}" = "tools/model_dir.py" ]; then echo "$MUSE_MODEL_DIR"; else echo 32768 32000; fi'),
            ):
                script = root / name
                script.write_text("#!/bin/sh\n" + command + "\n")
                script.chmod(0o755)
            env = {
                "PATH": tmp + ":" + os.environ["PATH"],
                "MUSE_MODEL_DIR": tmp,
                "MUSE_PYTHON": str(root / "python"),
                "MUSE_BINARY": "/bin/true",
            }

            def launch(*extra):
                return subprocess.run(
                    [
                        "bash",
                        "tools/serve.sh",
                        "--no-vision",
                        "--skip-ecc-check",
                        "--dry-run",
                        *extra,
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )

            self.assertIn("refusing", launch().stderr)
            env["MUSE_API_KEYS"] = "fake=ws"
            result = launch()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--adapter mrfakename --adapter-strength 0.75", result.stdout)
            self.assertNotIn("--allow-anonymous", result.stdout)
            self.assertIn("--kv-cache-ram-mib 2048", result.stdout)
            self.assertIn("--capacity 262144 ", result.stdout)
            self.assertIn("--batch-slots 3 ", result.stdout)
            self.assertIn("--batch-slots 1 ", launch("--batch-slots", "1").stdout)
            self.assertEqual(launch("--batch-slots", "4").returncode, 2)
            env["MUSE_BATCH_SLOTS"] = "2"
            self.assertIn("--batch-slots 2 ", launch().stdout)
            self.assertIn("--batch-slots 1 ", launch("--batch-slots", "1").stdout)
            del env["MUSE_BATCH_SLOTS"]
            env["MUSE_CAPACITY"] = "32k"
            self.assertIn("--batch-slots 1 ", launch().stdout)
            self.assertIn("--batch-slots 3 ", launch("--context-size", "256K").stdout)
            self.assertIn("--capacity 32768 ", launch().stdout)
            for flag, value, tokens in (
                ("--context-size", "128K", 131072),
                ("--ctx-size", "1M", 1048576),
                ("--capacity", "12345", 12345),
            ):
                with self.subTest(flag=flag):
                    run = launch(flag, value)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertIn(f"--capacity {tokens} ", run.stdout)
                    self.assertIn(f"Max Context:   {tokens} tokens", run.stdout)
            self.assertEqual(launch("--context-size").returncode, 2)
            for value in ("0", "511", "-1", "2M", "1048577", "128KB", "abc"):
                with self.subTest(value=value):
                    bad = launch("--context-size", value)
                    self.assertEqual(bad.returncode, 2)
                    self.assertIn("context size", bad.stderr)
            del env["MUSE_CAPACITY"]
            self.assertNotIn("--adapter ", launch("--no-lora").stdout)
            self.assertIn("--spec-draft-sampling probabilistic", result.stdout)
            self.assertIn("--assistant ", result.stdout)
            self.assertIn("--draft-block 4", result.stdout)
            self.assertIn("--temp 1.0 --top-k 64 --top-p 0.95 --seed 906", result.stdout)

            disabled = launch("--no-assistant").stdout
            self.assertIn("--spec-draft-sampling off", disabled)
            self.assertNotIn("--assistant ", disabled)
            self.assertNotIn("--draft-block ", disabled)
            self.assertIn("--draft-block adaptive", launch("--spec-draft-sampling", "auto").stdout)
            inv = launch("--fuse-gate-up", "--inv-shift", "7", "--inv-compact")
            self.assertEqual(inv.returncode, 0, inv.stderr)
            self.assertIn("--fuse-gate-up", inv.stdout)
            self.assertIn("--inv-shift 7", inv.stdout)
            self.assertIn("--inv-compact", inv.stdout)
            self.assertEqual(launch("--inv-shift", "10").returncode, 2)
            env.update(MUSE_SPEC_DRAFT_SAMPLING="off", MUSE_DRAFT_BLOCK="8")
            override = launch().stdout
            self.assertIn("--spec-draft-sampling off", override)
            self.assertIn("--draft-block 8", override)
            cli = launch("--spec-draft-sampling", "auto", "--draft-block", "adaptive").stdout
            self.assertIn("--spec-draft-sampling auto", cli)
            self.assertIn("--draft-block adaptive", cli)
