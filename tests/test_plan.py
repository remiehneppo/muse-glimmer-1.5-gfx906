"""Check dry-run sizes independently of the HIP allocator."""

import json
import subprocess
import sys


def plan(*args, error=None):
    proc = subprocess.run(
        [sys.argv[1], "--plan", *map(str, args)], capture_output=True, text=True, check=False
    )
    if error:
        if proc.returncode != 1 or proc.stdout or error not in proc.stderr:
            raise RuntimeError(proc)
    else:
        proc.check_returncode()
        return json.loads(proc.stdout)


if __name__ == "__main__":
    for mode in ("P1", "QG", "Q"):
        for c, m in ((1, 1), (8193, 511), (131072, 512), (1048576, 1), (1048576, 512)):
            a = plan(c, m, mode)
            ring = min(c, m + 2048)
            assert a["kv_local"] == 39 * ring * (544 if mode == "Q" else 1024)
            assert a["kv_global"] == 13 * c * (1024 if mode == "P1" else 544)
            base = 15673149440 + a["kv_local"] + a["kv_global"]
            assert a["padding"] == -base % 256
            scratch = a["scratch"]
            assert a["device_bytes"] == base + a["padding"] + scratch
            assert plan(c, m, mode, a["device_bytes"]) == a
            if m == 1:
                plan(c, m, mode, a["device_bytes"] - 1, error="VRAM allocation failed")
            else:
                assert plan(c, m, mode, a["device_bytes"] - 1) == plan(c, 256, mode)
    assert plan(8192, 512, "P1")["scratch"] == 120848640
    plan(8, 1, "P1", "-1", error="integer")
    plan(8, 1, "bad", error="unknown KV")
    plan(8, 9, "P1", error="chunk")
