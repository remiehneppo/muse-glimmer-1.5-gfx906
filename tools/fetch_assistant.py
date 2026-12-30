"""Resume downloads of the pinned DFlash-2 assistant checkpoint, verifying SHA-256."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import run

from .checkpoint import verify_file

MANIFEST_PATH = Path(__file__).resolve().with_name("assistant.json")
PIN = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
REVISION = PIN["revision"]
REPO = PIN["repo"]
ROOT = f"https://huggingface.co/{REPO}/resolve/{REVISION}"


def fetch(root: Path, name: str):
    path = root / name
    expected = PIN["files"][name]
    if path.exists():
        verify_file(path, expected)
        print(f"cached {name}", flush=True)
        return
    part = path.with_name(name + ".part")
    if part.exists() and part.stat().st_size > expected["size"]:
        part.unlink()
    if not part.exists() or part.stat().st_size < expected["size"]:
        run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "4",
                "--connect-timeout",
                "30",
                "--speed-limit",
                "1024",
                "--speed-time",
                "90",
                "-C",
                "-",
                "-o",
                str(part),
                f"{ROOT}/{name}",
            ],
            check=True,
        )
    try:
        verify_file(part, expected)
    except ValueError:
        part.unlink(missing_ok=True)
        raise
    part.rename(path)
    print(f"verified {name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    names = [
        name
        for name in PIN["files"]
        if not args.metadata_only or not name.endswith(".safetensors")
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda name: fetch(args.root, name), names))
