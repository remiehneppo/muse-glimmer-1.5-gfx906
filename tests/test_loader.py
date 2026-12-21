import subprocess
import sys
import tempfile
from pathlib import Path

from tools.index import SIZE


def check(exe, path, error):
    run = subprocess.run([exe, path], check=False, capture_output=True, text=True)
    if run.returncode != 1 or error not in run.stderr:
        raise RuntimeError(f"unexpected result {run.returncode}: {run.stderr}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "bad.gguf"
        with path.open("wb") as f:
            check(sys.argv[1], path, "15686273120")
            f.truncate(SIZE)
            check(sys.argv[1], path, "magic")
            f.write(b"GGUF\x03\0\0\0" + (731).to_bytes(8, "little") + (35).to_bytes(8, "little"))
            f.flush()
            check(sys.argv[1], path, "SHA256 mismatch")
