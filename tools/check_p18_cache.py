"""Compare DFlash after restoring an intermediate snapshot to a fresh run."""

import json
import os
import subprocess
import sys
from pathlib import Path

from tools.bench_longctx import digest, load_ids
from tools.bench_p14 import measure
from tools.mi50_telemetry import find_mi50_card


def check(binary, source):
    ids = load_ids(source, 8192)
    cmd = [
        binary,
        "--model",
        ".local/glimmer-target.mi50",
        "--assistant",
        ".local/glimmer-assistant.mi50",
        "--draft-block",
        "adaptive",
        "--serve",
        "--warmup",
        "--chunk",
        "512",
        "--capacity",
        "8448",
        "--adaptive-split-k",
        "--kv-cache-vram-mib",
        "1024",
        "--kv-cache-checkpoint-tokens",
        "4096",
    ]
    card = find_mi50_card()
    env = os.environ.copy()
    env.pop("HSA_OVERRIDE_GFX_VERSION", None)
    result = {}
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env
    ) as proc:
        # Run the reference last so it cannot seed the checkpoint under test.
        for phase, prompt, tokens, session, reset, cached, skip in (
            ("cold", ids, 1, "a", True, 0, 4096),
            ("switch", [42] * 512, 1, "b", True, 0, 0),
            ("restore", ids[:4096], 17, "a", False, 4096, 0),
            ("fresh", ids[:4096], 17, "c", True, 0, 2048),
        ):
            row = measure(
                proc,
                {
                    "ids": prompt,
                    "temp": 0,
                    "max_tokens": tokens,
                    "session_id": session,
                    "reset": reset,
                    "request_id": phase,
                },
                card,
            )
            if (
                not row["dflash"]
                or row["cached_tokens"] != cached
                or row["prefill_tokens_run"] != len(prompt) - cached
                or row["dflash_skipped_prefill_tokens"] != skip
                or len(row["out_ids"]) != tokens
            ):
                raise RuntimeError(f"{phase}: unexpected cache or output length")
            result[phase] = {
                k: row[k]
                for k in (
                    "cached_tokens",
                    "prefill_tokens_run",
                    "dflash_skipped_prefill_tokens",
                    "dflash_cycles",
                    "vram_hits",
                )
            }
            result[phase].update(ids_sha=digest(row["out_ids"]), n_out=tokens)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("muse-run failed")
    if (
        result["restore"]["ids_sha"] != result["fresh"]["ids_sha"]
        or result["restore"]["vram_hits"] <= result["switch"]["vram_hits"]
    ):
        raise RuntimeError("checkpoint restore mismatch")
    return result


if __name__ == "__main__":
    print(json.dumps(check(sys.argv[1], Path(sys.argv[2])), indent=2))
