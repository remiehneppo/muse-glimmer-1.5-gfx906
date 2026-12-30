"""Compare serial and packed fixed-schedule generation on an idle MI50.

Pass the usual native --serve command after --, without --batch-slots.
Run separately with --assistant/--spec-draft-sampling greedy or probabilistic.
"""

import argparse
import json
import os
import subprocess
from collections import Counter


def run(command, requests, slots):
    proc = subprocess.Popen(
        command + ["--batch-slots", str(slots)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    widths = Counter()
    results = {}
    streams = {key: [] for key in requests}

    def send(**fields):
        print(json.dumps(fields), file=proc.stdin, flush=True)

    def submit(key):
        body = requests[key]
        if slots > 1:
            body = dict(body, handle=key, op="submit", token_ack=True)
        send(**body)

    try:
        pending = iter(requests)
        for _ in range(min(slots, len(requests))):
            submit(next(pending))
        while len(results) < len(requests):
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"unexpected EOF, status {proc.poll()}")
            msg = json.loads(line)
            if "error" in msg:
                raise RuntimeError(msg["error"])
            if msg.get("accepted"):
                continue
            key = msg["request_id"]
            if slots > 1 and msg["handle"] != key:
                raise RuntimeError("request routed to wrong slot")
            if "token" in msg:
                streams[key].append(msg["token"])
                widths[msg.get("batch_size", 1)] += 1
                if slots > 1:
                    send(op="ack", handle=key, ack="next")
                continue
            if streams[key] != msg["out_ids"]:
                raise RuntimeError(f"stream mismatch for {key}")
            results[key] = msg
            if (key := next(pending, None)) is not None:
                submit(key)
    finally:
        proc.stdin.close()
        proc.stdout.close()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if proc.returncode:
        raise RuntimeError(f"engine exit {proc.returncode}")
    return results, widths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--holdout-seeds",
        type=int,
        default=0,
        help="Also compare paired sampled token distributions on VI/EN/Python",
    )
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--require-packed-heads", action="store_true")
    parser.add_argument("--require-target-graph", action="store_true")
    parser.add_argument("--lengths", default="71,113,157")
    parser.add_argument("--slots", type=int, choices=(2, 3), default=3)
    parser.add_argument("engine", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.engine[1:] if args.engine[:1] == ["--"] else args.engine
    if "--serve" not in cmd or "--batch-slots" in cmd or "--adaptive-split-k" in cmd:
        parser.error("provide fixed-schedule --serve command without --batch-slots")
    os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)
    requests = {}
    for mode, temp in [("greedy", 0.0), ("sample", 0.8)]:
        for i, length in enumerate(map(int, args.lengths.split(","))):
            key = f"{mode}-{i}"
            requests[key] = {
                "request_id": key,
                "workspace_id": f"ws{i}",
                "session_id": key,
                "stream": True,
                "reset": True,
                "ids": [100 + (j + i) % 43 for j in range(length)],
                "max_tokens": args.tokens,
                "temp": temp,
                "top_k": 32,
                "top_p": 0.95,
                "seed": 906 + i,
            }
    if args.holdout_seeds < 0:
        parser.error("negative seed count")
    if args.holdout_seeds:
        from .audit_p20 import chat

        cases = {
            "vi": "Viết ba cách kiểm tra chất lượng nước trong hồ cá.",
            "en": "Give three examples of migratory birds and their destinations.",
            "python": "Implement a stable merge of sorted iterators in Python.",
        }
        for seed in range(args.holdout_seeds):
            for label, prompt in cases.items():
                key = f"holdout-{label}-{seed}"
                requests[key] = dict(
                    requests["sample-0"],
                    request_id=key,
                    session_id=key,
                    workspace_id=label,
                    ids=chat(prompt),
                    seed=41000 + seed,
                    max_tokens=12,
                )
    serial, _ = run(cmd, requests, 1)
    multi, widths = run(cmd, requests, args.slots)
    rows = {}
    for key, ref in serial.items():
        row = multi[key]
        rows[key] = {
            "exact": ref["out_ids"] == row["out_ids"],
            "tokens": len(row["out_ids"]),
            "cycles": row.get("dflash_cycles", 0),
            "peak_mib": row["peak_vram_mib"],
            "graph_replays": row["graph_replays"],
            "packed_draft_heads": row["packed_draft_heads"],
            "target_graph_replays": row["target_graph_replays"],
        }
    passes = {}
    for width in range(1, 4):
        # All participants in these closed runs appear exactly once.
        contributions = sum(row[f"target_passes_b{width}"] for row in multi.values())
        passes[width], remainder = divmod(contributions, width)
        if remainder or (width > args.slots and contributions):
            raise RuntimeError("inconsistent target batch participation")
    distributions = {}
    if args.holdout_seeds:
        for label in cases:
            ids = [key for key in requests if key.startswith(f"holdout-{label}-")]

            def histogram(results, ids=ids):
                # Skip the first token, sampled before speculative verification.
                return Counter(
                    (pos, token)
                    for key in ids
                    for pos, token in enumerate(results[key]["out_ids"][1:])
                )

            left, right = histogram(serial), histogram(multi)
            n, m = sum(left.values()), sum(right.values())
            if not n or not m or any(not rows[k]["cycles"] for k in ids):
                raise RuntimeError("no sampled holdout verification")
            distributions[label] = {
                "seeds": len(ids),
                "post_anchor_tokens": m,
                "paired_exact": sum(rows[k]["exact"] for k in ids),
                "empirical_tv": 0.5
                * sum(
                    abs(left[t] / n - right[t] / m) for t in left.keys() | right.keys()
                ),
            }
    print(
        json.dumps(
            {
                "requests": rows,
                "emitted_by_width": widths,
                "holdout": distributions,
                "target_passes_by_width": passes,
            },
            indent=2,
        )
    )
    if not (passes[2] or passes[3]) or not all(r["exact"] for r in rows.values()):
        raise SystemExit(1)
    if any(r["cycles"] and r["graph_replays"] > r["cycles"] for r in rows.values()):
        raise SystemExit("assistant graph replays exceeded this slot's cycles")
    if args.require_packed_heads and not any(r["packed_draft_heads"] for r in rows.values()):
        raise SystemExit("no shared DFlash head projection")
    if args.require_target_graph and not any(r["target_graph_replays"] for r in rows.values()):
        raise SystemExit("no packed target graph replay")


if __name__ == "__main__":
    main()
