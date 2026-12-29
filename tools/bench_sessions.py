"""Sequential MI50 JSONL correctness and latency benchmark."""

import argparse
import json
import math
import statistics
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="build-native-hip/muse-run")
    parser.add_argument("--model", default=".local/glimmer-target.mi50")
    parser.add_argument("--sessions", nargs="+", type=int, default=[1, 4, 8, 16, 32])
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--compression", choices=["native", "lz4"], default="native")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--kv-mode", default="q4")
    parser.add_argument("--vram-mib", type=int, default=0)
    parser.add_argument("--ram-mib", type=int, default=16384)
    args = parser.parse_args()
    cmd = [
        args.binary,
        "--model",
        args.model,
        "--capacity",
        str(max(8192, args.tokens + 128)),
        "--chunk",
        "512",
        "--adaptive-split-k",
        "--kv-mode",
        args.kv_mode,
        "--serve",
        "--temp",
        "0",
        "--warmup",
    ]
    if not args.baseline:
        cmd += [
            "--kv-cache-ram-mib",
            str(args.ram_mib),
            "--kv-cache-vram-mib",
            str(args.vram_mib),
            "--kv-cache-compression",
            args.compression,
        ]
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as proc:

        def run(**params):
            print(json.dumps(params), file=proc.stdin, flush=True)
            result = json.loads(proc.stdout.readline())
            assert "error" not in result, result
            return result

        def request(i, **extra):
            return run(
                ids=[100 + i] + [200 + j % 193 for j in range(args.tokens - 1)],
                session_id=str(i),
                max_tokens=2,
                **extra,
            )

        request(99)
        if args.baseline:
            print(
                json.dumps(
                    [request(i, reset=True)["prefill_tok_s"] for i in range(args.runs)]
                )
            )
            return
        for count in args.sessions:
            run(clear_cache="all")
            begin = time.monotonic()
            cold = [request(i) for i in range(count)]
            hits = []
            for j in range(max(count, args.runs)):
                i = j % count
                hit = request(i)
                assert (
                    hit["out_ids"] == cold[i]["out_ids"]
                    and hit["cached_tokens"] == args.tokens
                ), hit
                hits.append(hit)
            summary = {
                "sessions": count,
                "compression": args.compression,
                "cold_save_ms": statistics.median(r["save_ms"] for r in cold),
                "tokens": args.tokens,
                "hits": len(hits),
                "seconds": time.monotonic() - begin,
                "cold_tok_s": statistics.median(r["prefill_tok_s"] for r in cold),
                "cache_bytes": hits[-1]["cache_bytes"],
                "vram_cache_bytes": hits[-1].get("vram_cache_bytes", 0),
                "vram_hits": hits[-1].get("vram_hits", 0),
                "ram_hits": hits[-1].get("ram_hits", 0),
                "vram_demotions": hits[-1].get("vram_demotions", 0),
            }
            for k in ("ttft_ms", "restore_ms", "save_ms"):
                values = sorted(r[k] for r in hits)
                summary[k] = {
                    "p50": statistics.median(values),
                    "p95": values[math.ceil(len(values) * 0.95) - 1],
                }
            print(json.dumps(summary), flush=True)
        proc.stdin.close()
        assert proc.wait() == 0


if __name__ == "__main__":
    main()
