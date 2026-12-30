"""Summarize the phase checklists without needing a GPU or project dependencies."""

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "docs"
MARKER = "<!-- progress -->"
OPTIONAL = {"P5", "P6", "P7"}


def _phase_number(phase):
    match = re.fullmatch(r"P(\d+)[a-z]?", phase)
    if not match:
        raise ValueError(f"invalid phase: {phase}")
    return int(match.group(1))


def _is_optimization(phase):
    return _phase_number(phase) >= 8


@dataclass
class Ticket:
    key: str
    title: str
    dependencies: list[str]
    steps: list[tuple[str, str]]
    blocker: str

    @property
    def count(self):
        return sum(mark.lower() == "x" for mark, _ in self.steps)

    @property
    def done(self):
        return self.count == len(self.steps)

    @property
    def next_step(self):
        return next((text for mark, text in self.steps if mark == " "), "")


def parse(path, known):
    text = path.read_text(encoding="utf-8")
    phase = path.name.split("-")[0]
    intro, *blocks = re.split(r"^## ", text, flags=re.MULTILINE)
    if not blocks or not intro.startswith(f"# {phase} · "):
        raise ValueError(f"{path}: invalid phase")
    tickets = []
    for block in blocks:
        key = block.splitlines()[0].strip()
        if not re.fullmatch(rf"{phase}-[0-9]{{2}}", key) or key in known:
            raise ValueError(f"{path}: invalid or duplicate ID {key}")
        title = re.search(r"^\*\*(.+)\*\*$", block, re.MULTILINE)
        deps = re.findall(r"^Phụ thuộc: (.+)$", block, re.MULTILINE)
        steps = re.findall(r"^- \[([ xX])\] (\S.*)$", block, re.MULTILINE)
        if not title or len(deps) != 1 or not steps or len(steps) != len(re.findall(r"^- ", block, re.MULTILINE)):
            raise ValueError(f"{key}: invalid title, dependencies or checklist")
        parents = [] if deps == ["—"] else deps[0].split(", ")
        blockers = re.findall(r"^Chờ: (.+)$", block, re.MULTILINE)
        ticket = Ticket(key, title[1], parents, steps, " ".join(blockers))
        if set(parents) - known.keys():
            raise ValueError(f"{key}: dependencies must appear earlier: {parents}")
        if ticket.count and not re.search(r"^Bằng chứng: \S", block, re.MULTILINE):
            raise ValueError(f"{key}: missing evidence")
        if ticket.done and (ticket.blocker or not all(known[k].done for k in parents)):
            raise ValueError(f"{key}: blocked or unfinished dependencies")
        known[key] = ticket
        tickets.append(ticket)
    return intro.splitlines()[0].split(" · ", 1)[1], tickets


def load(root):
    plan = (root / "IMPLEMENTATION_PLAN.md").read_text(encoding="utf-8")
    order = re.findall(r"^\| (P\d+[a-z]?) ·", plan, re.MULTILINE)
    paths = sorted((root / "tickets").glob("P*-*.md"))
    files = {p.name.split("-")[0]: p for p in paths}
    if not order or len(order) != len(paths) or set(order) != set(files):
        raise ValueError("phase files and implementation plan disagree")
    phases, known = {}, {}
    for phase in order:
        path = files[phase]
        phases[phase] = (path, *parse(path, known))
    return phases, known


def totals(items):
    tickets = sum(t.done for t in items)
    steps = sum(t.count for t in items)
    return f"{tickets}/{len(items)}", f"{steps}/{sum(len(t.steps) for t in items)}"


def reason(ticket, known):
    waiting = [key for key in ticket.dependencies if not known[key].done]
    return ticket.blocker or ", ".join(waiting)


def dashboard(phases, known):
    rows = ["| Giai đoạn | Ticket xong | Bước đã kiểm | Có thể tiếp tục |",
            "|---|---:|---:|---|"]
    groups = {"target": [], "optional": [], "opt": []}
    for phase, (path, title, items) in phases.items():
        bucket = "opt" if _is_optimization(phase) else ("optional" if phase in OPTIONAL else "target")
        groups[bucket].extend(items)
        ready = [f"[{t.key}]({path.name}#{t.key.lower()})" for t in items
                 if not t.done and not reason(t, known)]
        done, steps = totals(items)
        rows.append(f"| [{phase} · {title}]({path.name}) | {done} | {steps} | {', '.join(ready) or '—'} |")
    summary_groups = [("target", "Target P0–P4"), ("optional", "Tùy chọn P5–P7")]
    if groups["opt"]:
        last = max(_phase_number(phase) for phase in phases if _is_optimization(phase))
        summary_groups.append(("opt", f"Tối ưu MI50 P8–P{last}"))
    for key, label in summary_groups:
        done, steps = totals(groups[key])
        rows.append(f"| **{label}** | **{done}** | **{steps}** | |")
    for phase, (path, _, items) in phases.items():
        for t in items:
            if t.blocker:
                rows.append(f"\n- [{t.key}]({path.name}#{t.key.lower()}) · {t.blocker}")
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--phase", help="show next steps and dependencies, e.g. P1")
    mode.add_argument("--write", action="store_true", help="refresh the Markdown summary")
    mode.add_argument("--check", action="store_true", help="validate and reject a stale summary")
    args = parser.parse_args()
    try:
        phases, known = load(ROOT)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.phase:
        if args.phase not in phases:
            parser.error("unknown phase")
        for t in phases[args.phase][2]:
            print(f"{t.key} [{t.count}/{len(t.steps)}] {t.title}")
            if not t.done:
                waiting = reason(t, known)
                if waiting:
                    print(f"  Chờ: {waiting}")
                print(f"  → {t.next_step}")
        return
    summary = dashboard(phases, known)
    if not (args.write or args.check):
        for phase, (_, title, items) in phases.items():
            done, steps = totals(items)
            print(f"{phase:4} {done:5} ticket  {steps:6} bước  {title}")
        print("\nCó thể tiếp tục")
        for ticket in known.values():
            if not ticket.done and not reason(ticket, known):
                print(f"  {ticket.key} · {ticket.title} → {ticket.next_step}")
        for ticket in known.values():
            if ticket.blocker:
                print(f"Chờ {ticket.key} · {ticket.blocker}")
        return
    path = ROOT / "tickets" / "README.md"
    source = path.read_text(encoding="utf-8")
    if source.count(MARKER) != 2:
        parser.error("missing progress markers")
    before, _, after = source.split(MARKER)
    updated = MARKER.join([before, "\n\n" + summary + "\n\n", after])
    if args.write:
        path.write_text(updated, encoding="utf-8")
    elif updated != source:
        parser.error("stale summary: python -m tools.progress --write")
    print(f"OK · {len(phases)} phases · {len(known)} tickets")


if __name__ == "__main__":
    main()
