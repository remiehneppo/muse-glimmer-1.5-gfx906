"""Resume downloads of pinned text files, verifying before renaming each part."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import run

from .checkpoint import PIN, REVISION, SHARDS, verify_file

ROOT = (
    f"https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/resolve/{REVISION}"
)


def fetch(root, name):
    path = root / name
    expected = PIN["files"][name]
    if path.exists():
        verify_file(path, expected)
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
        name for name in PIN["files"] if not args.metadata_only or name not in SHARDS
    ]
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda name: fetch(args.root, name), names))
