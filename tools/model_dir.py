"""Resolve the runtime model directory independently of build and benchmark files."""

import os
from pathlib import Path


def model_dir() -> Path:
    if root := os.environ.get("MUSE_MODEL_DIR"):
        return Path(root)
    config = Path(".local/model-dir")
    if config.is_file():
        root = config.read_text(encoding="utf-8").strip()
        if root:
            return Path(root)
    return Path(".local")


if __name__ == "__main__":
    print(model_dir())
