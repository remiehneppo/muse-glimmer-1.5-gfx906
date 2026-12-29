"""ABBA decode and prefill-chunk probes on synthetic KV for two muse-run binaries.

`--probe-pos` fills the KV with neutral data, so these numbers isolate kernel cost at a
given depth. They do not measure whole-prompt prefill or text quality. Run from the
repository root with HSA_OVERRIDE_GFX_VERSION unset.
"""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
from pathlib import Path


def probe(binary, model, pos, mode, tokens, chunk, extra):
    reserve = chunk if mode == "pp" else tokens + 1
    cmd = [
        binary,
        "--model",
        model,
        "--capacity",
        str(max(chunk, pos + reserve)),
        "--chunk",
        str(chunk),
        "--adaptive-split-k",
        "--probe-pos",
        str(pos),
        *extra,
    ]
    if mode == "pp":
        cmd.append("--probe-prefill")
    else:
        cmd += ["--max-tokens", str(tokens)]
    env = os.environ.copy()
    env.pop("HSA_OVERRIDE_GFX_VERSION", None)
    out = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env).stdout
    rows = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    if mode == "pp":
        return statistics.median(r["tok_s"] for r in rows), rows
    return rows[-1]["decode_tok_s"], rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--base-arg", action="append", default=[])
    ap.add_argument("--new-arg", action="append", default=[])
    ap.add_argument("--model", default=".local/glimmer-target.mi50")
    ap.add_argument("--positions", type=int, nargs="+", default=[16384, 32768, 65536, 131072, 262144])
    ap.add_argument("--mode", choices=["tg", "pp"], default="tg")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--out")
    ap.add_argument("extra", nargs="*")
    a = ap.parse_args()
    if a.rounds < 1 or not 4 <= a.tokens <= 128 or not 2 <= a.chunk <= 1024:
        ap.error("invalid round count, token count or chunk")
    if set(a.extra + a.base_arg + a.new_arg) & {
        "--model",
        "--capacity",
        "--chunk",
        "--probe-pos",
        "--probe-prefill",
        "--max-tokens",
    }:
        ap.error("set probe dimensions through benchmark options")
    reserve = a.chunk if a.mode == "pp" else a.tokens + 1
    if any(pos < 0 or pos + reserve > 1 << 20 for pos in a.positions):
        ap.error("probe exceeds 1M context including the timed steps")
    if "--sparse-prefill" in a.extra + a.base_arg + a.new_arg and (
        max(a.positions) + reserve > 262144 or a.chunk > 512 or a.mode != "pp"
    ):
        ap.error("sparse requires prefill probes with capacity <= 262144 and chunk <= 512")
    builds = {
        tag: {"path": binary, "sha256": hashlib.sha256(Path(binary).read_bytes()).hexdigest()}
        for tag, binary in (("base", a.base), ("new", a.new))
    }
    report = []
    for pos in a.positions:
        samples = {"base": [], "new": []}
        records = []
        for r in range(a.rounds):
            order = ("base", "new") if r % 2 == 0 else ("new", "base")  # ABBA
            for tag in order:
                binary = a.base if tag == "base" else a.new
                flags = a.extra + (a.base_arg if tag == "base" else a.new_arg)
                speed, raw = probe(binary, a.model, pos, a.mode, a.tokens, a.chunk, flags)
                samples[tag].append(speed)
                records.append({"build": tag, "round": r, "trials": raw})
        row = {
            "pos": pos,
            "mode": a.mode,
            "base": statistics.median(samples["base"]),
            "new": statistics.median(samples["new"]),
            "samples": samples,
        }
        row["ratio"] = round(row["new"] / row["base"], 4)
        print(json.dumps({k: v for k, v in row.items() if k != "samples"}), flush=True)
        row.update(builds=builds, options=vars(a), records=records)
        report.append(row)
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
