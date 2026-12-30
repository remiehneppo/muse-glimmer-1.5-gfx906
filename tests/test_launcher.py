import os
import subprocess
import tempfile
import unittest
from pathlib import Path


class LauncherTests(unittest.TestCase):
    def test_tailscale_auth_lora_and_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in ("adapters/mrfakename", "target"):
                (root / path).mkdir(parents=True)
            for path in (
                "target/tokenizer.json",
                "target/chat_template.jinja",
                "glimmer-target.mi50",
            ):
                (root / path).touch()
            for name, command in (
                ("tailscale", "echo 100.64.1.2"),
                ("awk", "echo 65536 6144"),
                ("python", "echo 32768 32000"),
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
                        "tools/serve-256k-subagents.sh",
                        "--no-vision",
                        "--no-assistant",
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
            self.assertNotIn("--adapter ", launch("--no-lora").stdout)
