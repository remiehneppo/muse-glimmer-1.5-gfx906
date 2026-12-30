import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import progress


class Progress(unittest.TestCase):
    def test_repository_dashboard(self):
        phases, known = progress.load(progress.ROOT)
        page = (progress.ROOT / "tickets/README.md").read_text(encoding="utf-8")
        self.assertEqual(page.split(progress.MARKER)[1].strip(), progress.dashboard(phases, known),
                         "Run python -m tools.progress --write")

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        tickets = self.root / "tickets"
        tickets.mkdir()
        (self.root / "IMPLEMENTATION_PLAN.md").write_text("| P0 · Test |\n")
        self.page = tickets / "README.md"
        self.page.write_text("Intro\n<!-- progress -->\n<!-- progress -->\nEnd")
        self.phase = tickets / "P0-test.md"
        self.source = """# P0 · Test
## P0-01
**First**
Phụ thuộc: —
- [x] Implement
- [ ] Verify
Bằng chứng: host log
## P0-02
**Second**
Phụ thuộc: P0-01
- [ ] Test
"""
        self.phase.write_text(self.source)

    def test_invalid_updates(self):
        for old, new in [
            ("Bằng chứng: host log", ""),
            ("P0-02", "P0-01"),
            ("Phụ thuộc: —", "Phụ thuộc: P0-02"),
            ("[ ] Test", "[x] Test\nBằng chứng: test log"),
            ("[ ] Test", "[?] Test"),
            ("[ ] Verify", "[x] Verify\nChờ: hardware"),
        ]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                self.phase.write_text(self.source.replace(old, new))
                progress.load(self.root)

    def test_recompute_and_unlock(self):
        def run(flag):
            with patch.object(progress, "ROOT", self.root), patch.object(sys, "argv", ["progress", flag]):
                progress.main()

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            run("--write")
            self.assertIn("**1/3**", self.page.read_text())
            self.assertNotIn("#p0-02", self.page.read_text())
            self.phase.write_text(self.source.replace("[ ] Verify", "[x] Verify"))
            with self.assertRaises(SystemExit) as error:
                run("--check")
            self.assertEqual(error.exception.code, 2)
            run("--write")
            run("--check")
            self.assertIn("#p0-02", self.page.read_text())
            self.assertTrue(self.page.read_text().endswith("End"))

    def test_optimization_bucket(self):
        (self.root / "IMPLEMENTATION_PLAN.md").write_text(
            "| P0 · Test |\n| P8 · Decode |\n| P10 · DFlash |\n| P14 · Agent |\n"
        )
        (self.root / "tickets" / "P8-decode.md").write_text(
            "# P8 · Decode\n## P8-01\n**Opt A**\nPhụ thuộc: P0-01\n- [ ] Step\n"
        )
        (self.root / "tickets" / "P10-dflash.md").write_text(
            "# P10 · DFlash\n## P10-01\n**Opt B**\nPhụ thuộc: P8-01\n- [ ] Step\n"
        )
        (self.root / "tickets" / "P14-agent.md").write_text(
            "# P14 · Agent\n## P14-01\n**Opt C**\nPhụ thuộc: P10-01\n- [ ] Step\n"
        )
        phases, known = progress.load(self.root)
        table = progress.dashboard(phases, known)
        self.assertIn("**Tối ưu MI50 P8–P14** | **0/3** | **0/3**", table)
        self.assertIn("**Target P0–P4** | **0/2** | **1/3**", table)

    def test_future_optimization_phase_p21(self):
        (self.root / "IMPLEMENTATION_PLAN.md").write_text(
            "| P0 · Test |\n| P8 · Decode |\n| P21 · Future |\n"
        )
        (self.root / "tickets" / "P8-decode.md").write_text(
            "# P8 · Decode\n## P8-01\n**Opt A**\nPhụ thuộc: P0-01\n- [ ] Step\n"
        )
        (self.root / "tickets" / "P21-future.md").write_text(
            "# P21 · Future\n## P21-01\n**Future**\nPhụ thuộc: P8-01\n- [ ] Step\n"
        )
        phases, known = progress.load(self.root)
        table = progress.dashboard(phases, known)
        self.assertIn("**Tối ưu MI50 P8–P21** | **0/2** | **0/2**", table)
        self.assertIn("**Target P0–P4** | **0/2** | **1/3**", table)
