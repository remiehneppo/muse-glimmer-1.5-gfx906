"""Compare FP32 and fused A8 encoding on local images, in ABBA order."""

import argparse
import base64
import contextlib
import json
import os
import statistics
import subprocess
import tempfile
from pathlib import Path

from .model_dir import model_dir
from .vision import decode_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--vision-max-tokens", type=int, default=1024)
    args = parser.parse_args()
    rocm = Path(os.environ.get("ROCM_PATH", "/opt/rocm"))
    revision = json.loads(Path(__file__).with_name("target.json").read_text())["revision"]
    existing = Path("build-native-hip/bench-vision")
    openssl = (rocm / "include/openssl/ssl.h").exists() or Path("/usr/include/openssl/ssl.h").exists()
    with contextlib.ExitStack() as stack:
        tmpdir = None
        if existing.exists():
            exe = existing
        else:
            cmd = [rocm / "bin/hipcc", "-O3", f'-DMUSE_REVISION="{revision}"', "-ffp-contract=off", "--offload-arch=gfx906", "-std=c++20", "-Isrc", "tools/bench_vision.hip.cpp", "-lrocblas"]
            if openssl:
                cmd += ["-DMUSE_OPENSSL=1", "-lcrypto"]
            tmpdir = stack.enter_context(tempfile.TemporaryDirectory())
            exe = Path(tmpdir) / "bench-vision"
            subprocess.run([*cmd, "-o", exe], check=True)
        with subprocess.Popen(
            [exe, model_dir() / "glimmer-vision.mi50"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as proc:
            for path in args.images:
                fmt = "png" if path.suffix.lower() == ".png" else "jpeg"
                payload = base64.b64encode(path.read_bytes()).decode()
                frame = decode_image(
                    f"data:image/{fmt};base64,{payload}", args.vision_max_tokens
                )
                proc.stdin.write(len(frame).to_bytes(4, "little"))
                proc.stdin.write(frame)
                proc.stdin.flush()
                row = json.loads(proc.stdout.readline())
                for mode in "AB":
                    row[mode] = statistics.median(
                        t
                        for key, t in zip("ABBAABBA", row["samples_ms"], strict=True)
                        if key == mode
                    )
                print(
                    json.dumps(
                        {"image": path.name, **row, "speedup": row["A"] / row["B"]}
                    ),
                    flush=True,
                )
            proc.stdin.close()
            if proc.wait():
                raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
