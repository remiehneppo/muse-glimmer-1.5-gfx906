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
                ("python", 'if [ "${1:-}" = "tools/model_dir.py" ]; then if [ "${2:-}" = "--adapter" ]; then echo "$MUSE_MODEL_DIR/adapters"; else echo "$MUSE_MODEL_DIR"; fi; else echo 32768 32000; fi'),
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

            # Default host is 127.0.0.1 with local anonymous access allowed.
            local_default = launch()
            self.assertEqual(local_default.returncode, 0, local_default.stderr)
            self.assertIn("--host 127.0.0.1 ", local_default.stdout)
            self.assertIn("--allow-anonymous", local_default.stdout)

            # Tailscale bind refuses anonymous access without API keys.
            self.assertIn("refusing", launch("--host", "tailscale").stderr)
            env["MUSE_HOST"] = "tailscale"
            self.assertIn("refusing", launch().stderr)
            env["MUSE_API_KEYS"] = "fake=ws"
            result = launch()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--host 100.64.1.2 ", result.stdout)
            # LoRA is opt-in by default
            self.assertNotIn("--adapter ", result.stdout)
            self.assertIn("--adapter mrfakename --adapter-strength 0.75", launch("--adapter", "mrfakename").stdout)
            env["MUSE_ADAPTER"] = "mrfakename"
            self.assertIn("--adapter mrfakename --adapter-strength 0.75", launch().stdout)
            self.assertNotIn("--adapter ", launch("--no-lora").stdout)
            del env["MUSE_ADAPTER"]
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

    def test_model_and_hf_repo_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stub_bin = root / "bin"
            stub_bin.mkdir()
            cache_adapters = root / "cache-adapters"
            (cache_adapters / "meepen").mkdir(parents=True)
            for name, command in (
                ("tailscale", "echo 100.64.1.2"),
                ("awk", "echo 65536 6144"),
                (
                    "python",
                    'if [ "${1:-}" = "tools/model_dir.py" ]; then '
                    'if [ "${2:-}" = "--hf-repo" ]; then echo "$FAKE_HF_DIR"; '
                    'elif [ "${2:-}" = "--adapter" ]; then '
                    'case "${3:-}" in mrfakename|AtomicChat|meepen) if [ -e "$5/$3" ]; then echo "$5"; else echo "$FAKE_CACHE_ADAPTERS"; fi ;; *) echo "ERROR: unknown adapter" >&2; exit 1 ;; esac; '
                    'else echo "$MUSE_MODEL_DIR"; fi; '
                    'else echo 32768 32000; fi',
                ),
            ):
                script = stub_bin / name
                script.write_text("#!/bin/sh\n" + command + "\n")
                script.chmod(0o755)

            full_dir = root / "full"
            (full_dir / "target").mkdir(parents=True)
            (full_dir / "adapters/mrfakename").mkdir(parents=True)
            for rel in (
                "glimmer-target.mi50",
                "glimmer-assistant.mi50",
                "glimmer-vision.mi50",
                "target/tokenizer.json",
                "target/chat_template.jinja",
            ):
                (full_dir / rel).touch()

            min_dir = root / "minimal"
            min_dir.mkdir()
            for rel in (
                "glimmer-target.mi50",
                "tokenizer.json",
                "chat_template.jinja",
            ):
                (min_dir / rel).touch()

            base_env = {
                "PATH": str(stub_bin) + ":" + os.environ["PATH"],
                "MUSE_MODEL_DIR": str(full_dir),
                "FAKE_HF_DIR": str(min_dir),
                "FAKE_CACHE_ADAPTERS": str(cache_adapters),
                "MUSE_PYTHON": str(stub_bin / "python"),
                "MUSE_BINARY": "/bin/true",
                "MUSE_API_KEYS": "fake=ws",
            }

            def launch(*extra, env_override=None):
                env = {**base_env, **(env_override or {})}
                return subprocess.run(
                    [
                        "bash",
                        "tools/serve.sh",
                        "--skip-ecc-check",
                        "--dry-run",
                        *extra,
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )

            # -m pointing to full local directory (LoRA stays off unless requested)
            r_dir = launch("-m", str(full_dir))
            self.assertEqual(r_dir.returncode, 0, r_dir.stderr)
            self.assertIn(f"--model {full_dir}/glimmer-target.mi50", r_dir.stdout)
            self.assertIn(f"--tokenizer {full_dir}/target/tokenizer.json", r_dir.stdout)
            self.assertIn(f"--chat-template {full_dir}/target/chat_template.jinja", r_dir.stdout)
            self.assertIn(f"--assistant {full_dir}/glimmer-assistant.mi50", r_dir.stdout)
            self.assertIn(f"--vision {full_dir}/glimmer-vision.mi50", r_dir.stdout)
            self.assertNotIn("--adapter ", r_dir.stdout)
            self.assertIn("--adapter mrfakename", launch("-m", str(full_dir), "--adapter", "mrfakename").stdout)

            # -m pointing to explicit .mi50 file
            r_file = launch("-m", str(full_dir / "glimmer-target.mi50"))
            self.assertEqual(r_file.returncode, 0, r_file.stderr)
            self.assertIn(f"--model {full_dir}/glimmer-target.mi50", r_file.stdout)
            self.assertIn(f"--tokenizer {full_dir}/target/tokenizer.json", r_file.stdout)

            # -m pointing to minimal dir gracefully disables missing optional defaults
            r_min = launch("-m", str(min_dir))
            self.assertEqual(r_min.returncode, 0, r_min.stderr)
            self.assertIn(f"--tokenizer {min_dir}/tokenizer.json", r_min.stdout)
            self.assertIn(f"--chat-template {min_dir}/chat_template.jinja", r_min.stdout)
            self.assertNotIn("--vision ", r_min.stdout)
            self.assertNotIn("--assistant ", r_min.stdout)
            self.assertIn("--spec-draft-sampling off", r_min.stdout)
            self.assertNotIn("--adapter ", r_min.stdout)
            self.assertIn("disabling vision", r_min.stderr)
            self.assertIn("disabling DFlash-2", r_min.stderr)

            # Explicit --adapter on minimal dir resolves via tools/model_dir.py --adapter
            r_auto_adapter = launch("-m", str(min_dir), "--adapter", "meepen")
            self.assertEqual(r_auto_adapter.returncode, 0, r_auto_adapter.stderr)
            self.assertIn(f"--adapters-dir {cache_adapters} --adapter meepen", r_auto_adapter.stdout)

            # -hf resolves via tools/model_dir.py --hf-repo and annotates Model summary
            r_hf = launch("-hf", "tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50")
            self.assertEqual(r_hf.returncode, 0, r_hf.stderr)
            self.assertIn("(hf: tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50)", r_hf.stdout)
            self.assertIn(f"--model {min_dir}/glimmer-target.mi50", r_hf.stdout)

            # MUSE_HF_REPO env default works too
            r_env_hf = launch(env_override={"MUSE_HF_REPO": "tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50"})
            self.assertEqual(r_env_hf.returncode, 0, r_env_hf.stderr)
            self.assertIn("(hf: tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50)", r_env_hf.stdout)

            # Mutual exclusivity between -m and -hf
            r_both = launch("-m", str(full_dir), "-hf", "tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50")
            self.assertEqual(r_both.returncode, 2)
            self.assertIn("not both", r_both.stderr)

            # MUSE_MODEL_DIR pointing to minimal dir also gracefully disables missing defaults
            r_env_min = launch(env_override={"MUSE_MODEL_DIR": str(min_dir)})
            self.assertEqual(r_env_min.returncode, 0, r_env_min.stderr)
            self.assertNotIn("--vision ", r_env_min.stdout)
            self.assertNotIn("--assistant ", r_env_min.stdout)
            self.assertNotIn("--adapter ", r_env_min.stdout)

            # Sysfs VRAM unavailable with --skip-ecc-check falls back cleanly
            no_sysfs_py = stub_bin / "python_nosysfs"
            no_sysfs_py.write_text(
                "#!/bin/sh\n"
                'if [ "${1:-}" = "tools/model_dir.py" ]; then echo "$MUSE_MODEL_DIR"; '
                'else echo 0 0; fi\n'
            )
            no_sysfs_py.chmod(0o755)
            r_nosysfs = launch(env_override={"MUSE_PYTHON": str(no_sysfs_py)})
            self.assertEqual(r_nosysfs.returncode, 0, r_nosysfs.stderr)
            self.assertIn("unavailable (sysfs skipped)", r_nosysfs.stdout)
            self.assertIn("--kv-cache-vram-mib 0", r_nosysfs.stdout)

            # Relative -m path resolves against caller cwd (not repo root)
            serve_sh = str(Path("tools/serve.sh").resolve())
            r_rel = subprocess.run(
                ["bash", serve_sh, "-m", "./full", "--skip-ecc-check", "--dry-run"],
                cwd=str(root),
                env=base_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_rel.returncode, 0, r_rel.stderr)
            self.assertIn(f"--model {root}/./full/glimmer-target.mi50", r_rel.stdout)

            # -hf overrides MUSE_MODEL env var
            r_hf_env = launch(
                "-hf",
                "tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50",
                env_override={"MUSE_MODEL": "/wrong/override.mi50"},
            )
            self.assertEqual(r_hf_env.returncode, 0, r_hf_env.stderr)
            self.assertIn(f"--model {min_dir}/glimmer-target.mi50", r_hf_env.stdout)
            self.assertNotIn("/wrong/override.mi50", r_hf_env.stdout)

            # Unknown/failing --adapter exits non-zero even if adapters/ dir exists
            (full_dir / "adapters/bad").mkdir(parents=True)
            r_bad_ad = launch("-m", str(full_dir), "--adapter", "bad")
            self.assertNotEqual(r_bad_ad.returncode, 0)
            self.assertIn("unknown adapter", r_bad_ad.stderr)

            # Non-numeric VRAM telemetry fails cleanly
            bad_vram_py = stub_bin / "python_badvram"
            bad_vram_py.write_text(
                "#!/bin/sh\n"
                'if [ "${1:-}" = "tools/model_dir.py" ]; then echo "$MUSE_MODEL_DIR"; '
                'else echo not-a-number; fi\n'
            )
            bad_vram_py.chmod(0o755)
            r_bad_vram = launch(env_override={"MUSE_PYTHON": str(bad_vram_py)})
            self.assertNotEqual(r_bad_vram.returncode, 0)
            self.assertIn("unexpected VRAM telemetry output", r_bad_vram.stderr)
