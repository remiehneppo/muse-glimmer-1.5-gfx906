"""Measure a running Muse gateway without launching another model.

Example: python -m tools.bench_multi --url http://localhost:8000 --clients 1,2,3
    --log .local/logs/inference.jsonl --output results.json --pi

Use MUSE_BENCH_API_KEY for an authenticated HTTP endpoint. Pi uses its own
configured muse provider. Only timing, counts, and numeric telemetry are saved.
"""

import argparse
import concurrent.futures
import http.client
import itertools
import json
import math
import os
import statistics
import subprocess
import threading
import time
import urllib.request
import uuid
from pathlib import Path

MODEL = "muse-glimmer-1.5-30b"
DEVICE = Path("/sys/class/drm/card0/device")
REPORT_FIELDS = (
    "queue_ms",
    "ttft_ms",
    "decode_tok_s",
    "decode_p95_ms",
    "cached_tokens",
    "dflash_cycles",
    "target_graph_replays",
    "packed_draft_heads",
    "graph_replays",
    "target_passes_b1",
    "target_passes_b2",
    "target_passes_b3",
    "dflash_accept_rate",
    "verified_emitted",
    "standalone_tokens",
    "save_ms",
    "restore_ms",
    "peak_vram_mib",
)
PI_TASKS = (
    "HIP execution planning: what is min(262144, 2048 + 512) for the SWA ring?",
    "Gateway cancellation: what identifier routes a stop signal to just one request?",
    "KV memory planning: how many MiB is 5 * 2 * 2048 * 1024 * 2 bytes?",
)


def percentiles(values):
    values = sorted(values)
    if not values:
        return {}
    out = {"n": len(values), "p50": statistics.median(values)}
    for p in (95, 99):
        if len(values) >= 100 // (100 - p):
            out[f"p{p}"] = values[math.ceil(len(values) * p / 100) - 1]
    return out


def read_number(path):
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def telemetry(device, pid):
    result = {}
    for file, name, divisor in (
        ("gpu_busy_percent", "gpu_busy_pct", 1),
        ("mem_info_vram_used", "vram_mib", 2**20),
    ):
        value = read_number(device / file)
        if value is not None:
            result[name] = round(value / divisor, 3)
    for hw in device.glob("hwmon/hwmon*"):
        for field, name, divisor in (
            ("power1_input", "power_w", 1e6),
            ("power1_cap", "cap_w", 1e6),
            ("temp1_input", "edge_c", 1000),
            ("temp2_input", "junction_c", 1000),
            ("temp3_input", "memory_c", 1000),
        ):
            value = read_number(hw / field)
            if value is not None:
                result[name] = value / divisor
    for path in device.glob("ras/*_err_count"):
        try:
            for line in path.read_text().splitlines():
                key, val = line.split(":")
                name = "ecc_" + key.strip()
                result[name] = result.get(name, 0) + int(val)
        except (OSError, ValueError):
            continue
    for path in (Path("/proc/meminfo"), Path(f"/proc/{pid}/status")):
        try:
            for line in path.read_text().splitlines():
                field, _, value = line.partition(":")
                if field in ("MemAvailable", "SwapFree", "VmRSS", "VmPin", "VmSwap"):
                    result[field + "_mib"] = int(value.split()[0]) / 1024
        except (OSError, ValueError):
            continue
    # amdgpu measures packets over one second. Read this last so other values
    # are sampled together, and account for it in the poll interval.
    try:
        sent, received, packet = map(int, (device / "pcie_bw").read_text().split())
        if min(sent, received) >= 0 and packet > 0:
            result.update(pcie_tx_packets=sent, pcie_rx_packets=received)
    except (OSError, ValueError):
        pass
    return result


def request(url, path, timeout, *, payload=None, ident=None):
    headers = {}
    if key := os.getenv("MUSE_BENCH_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    if ident:
        headers["X-Request-Id"] = ident
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode()
    req = urllib.request.Request(url + path, data, headers)
    return urllib.request.urlopen(req, timeout=timeout)


def health(url):
    with request(url, "/health", 3) as stream:
        return json.load(stream)["engine"]


def sample(url, device, pid, started):
    out = {"at_s": round(time.monotonic() - started, 3)}
    with request(url, "/metrics", 3) as stream:
        for line in stream:
            key, _, value = line.decode().strip().partition(" ")
            if key in {
                "muse_engine_alive",
                "muse_active_requests",
                "muse_queued_requests",
                "muse_active_slots",
                "muse_batch_size",
                "muse_dflash_active_slots",
                "muse_subprocess_restarts_total",
                "muse_requests_failed_total",
                "muse_requests_cancelled_total",
                "muse_kv_cache_vram_demotions",
                "muse_kv_cache_ram_hits",
                "muse_kv_cache_vram_hits",
                "muse_peak_vram_mib",
            }:
                out[key] = float(value)
    out.update(telemetry(device, pid))
    return out


def fault(initial, current):
    if not current.get("muse_engine_alive", 0):
        return "engine unavailable"
    for key in ("muse_subprocess_restarts_total", "ecc_ce", "ecc_ue"):
        if current.get(key, 0) > initial.get(key, 0):
            return f"{key} increased"
    return None


def read_stream(stream, started, stop):
    deltas = []
    usage = None
    completion = None
    for line in stream:
        if stop.is_set():
            raise RuntimeError("monitor reported a fault")
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        obj = json.loads(data)
        if obj.get("error"):
            raise RuntimeError("gateway returned a streaming error")
        usage = obj.get("usage") or usage
        for choice in obj["choices"]:
            completion = choice.get("finish_reason") or completion
            delta = choice.get("delta", {})
            if any(delta.get(k) for k in ("content", "commentary", "tool_calls")):
                deltas.append(time.monotonic())
    else:
        raise RuntimeError("missing [DONE]")
    if not usage or completion not in {"length", "stop", "tool_calls"}:
        raise RuntimeError("missing usage or finish reason")
    # Public SSE chunks may combine multiple tokens or omit hidden reasoning.
    return {
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "first_delta_ms": round((deltas[0] - started) * 1000, 3) if deltas else None,
        "inter_delta_ms": percentiles(
            round((b - a) * 1000, 3) for a, b in itertools.pairwise(deltas)
        ),
        "finish": completion,
    }


def pi_command(task):
    return [
        "pi",
        "--provider",
        "muse",
        "--model",
        MODEL,
        "--thinking",
        "off",
        "-p",
        "--no-session",
        "--no-extensions",
        "--no-mcp",
        "--no-skills",
        "--no-context-files",
        "--no-tools",
        "--mode",
        "json",
        "--system-prompt",
        "Answer with the requested value or identifier only.",
        task,
    ]


def pi_turn(task, timeout, stop):
    with subprocess.Popen(
        pi_command(task), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    ) as proc:
        deadline = time.monotonic() + timeout
        try:
            while True:
                if stop.is_set() or time.monotonic() > deadline:
                    raise RuntimeError("Pi workload stopped or timed out")
                try:
                    data, _ = proc.communicate(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if proc.poll() is None:
                proc.kill()
        if proc.returncode:
            raise RuntimeError(f"Pi exited {proc.returncode}")
    for line in reversed(data.splitlines()):
        event = json.loads(line)
        msg = event.get("message", {})
        if event.get("type") == "message_end" and msg.get("role") == "assistant":
            if (
                msg.get("stopReason") not in {"stop", "length"}
                or msg.get("model") != MODEL
            ):
                raise RuntimeError("unexpected Pi model or result")
            return {
                "completion_tokens": msg["usage"]["output"],
                "finish": msg["stopReason"],
            }
    raise RuntimeError("missing Pi answer")


def merge_log(path, offset, requests):
    """Only correlate our own HTTP IDs. Never save conversations or identifiers."""
    windows = {}
    with path.open("rb") as stream:
        stream.seek(offset)
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            row = requests.get(event.get("request_id"))
            if row is None:
                continue
            if event.get("event") in ("first_token", "request_end") and "time" in event:
                windows.setdefault(event["request_id"], {})[event["event"]] = event[
                    "time"
                ]
            if event.get("event") == "first_token":
                row["queued_to_first_token_ms"] = event["elapsed_ms"]
            if event.get("event") == "request_end":
                for field in REPORT_FIELDS:
                    if isinstance(event.get(field), (int, float)):
                        row[field] = event[field]
    if len(windows) != len(requests) or any(len(w) != 2 for w in windows.values()):
        return None
    # Boundaries are log wall times from the same process. Overlapping streams
    # demonstrate in-flight generations, not fused GPU kernel execution.
    return max(
        sum(
            w["first_token"] <= start["first_token"] <= w["request_end"]
            for w in windows.values()
        )
        for start in windows.values()
    )


def summarize(rows):
    return {
        name: percentiles(r[name] for r in rows if r.get(name) is not None)
        for name in (
            "wall_ms",
            "first_delta_ms",
            "queued_to_first_token_ms",
            *REPORT_FIELDS,
        )
        if any(r.get(name) is not None for r in rows)
    }


def run_group(args, clients, stop, session_prefix, *, pi=False):
    ready = threading.Barrier(clients)
    id_prefix = uuid.uuid4().hex
    offset = args.log.stat().st_size if args.log and not pi else None

    def worker(i):
        ident = f"p21_{id_prefix}_{i}"
        ready.wait(timeout=10)
        t0 = time.monotonic()
        try:
            if pi:
                row = pi_turn(PI_TASKS[i], args.timeout, stop)
            else:
                context = args.context[i % len(args.context)]
                task = ident if args.cold else str(i)
                payload = {
                    "model": MODEL,
                    "messages": [
                        {
                            "role": "user",
                            "content": f"Task {task}. {context}\nList the integers from {i} to 5000 in words.",
                        }
                    ],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "max_tokens": args.max_tokens,
                    "temperature": 0,
                    "seed": 906,
                    "session_id": f"p21_{session_prefix}_{i}",
                }
                with request(
                    args.url,
                    "/v1/chat/completions",
                    args.timeout,
                    payload=payload,
                    ident=ident,
                ) as stream:
                    row = read_stream(stream, t0, stop)
        except (
            OSError,
            http.client.HTTPException,
            ValueError,
            RuntimeError,
            KeyError,
        ) as exc:
            row = {
                "error": type(exc).__name__,
                "http_status": getattr(exc, "code", None),
            }
        end = time.monotonic()
        return (
            ident,
            {"client": i, "wall_ms": round((end - t0) * 1000, 3), **row},
            t0,
            end,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as pool:
        result = list(pool.map(worker, range(clients)))
    rows = {ident: row for ident, row, _, _ in result}
    overlap = merge_log(args.log, offset, rows) if offset is not None else None
    wall = max(end for _, _, _, end in result) - min(t0 for _, _, t0, _ in result)
    return {
        "workload": "pi" if pi else "http",
        "clients": clients,
        "wall_s": round(wall, 4),
        "rows": list(rows.values()),
        "max_overlapping_streams": overlap,
        "completion_tok_s": round(
            sum(r.get("completion_tokens", 0) for r in rows.values()) / wall, 3
        ),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--clients", default="1,2,3")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--min-prompt-tokens", type=int, default=0,
                        help="Fail if any HTTP prompt was shorter than expected")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument(
        "--duration",
        type=float,
        default=0,
        help="Minimum HTTP workload duration in seconds",
    )
    parser.add_argument(
        "--context-file",
        action="append",
        type=Path,
        help="UTF-8 prompt prefix, round robin",
    )
    parser.add_argument(
        "--log",
        type=Path,
        help="Local gateway JSONL log for per-request engine metrics",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", type=Path, default=DEVICE)
    parser.add_argument(
        "--cold",
        action="store_true",
        help="Vary the prompt prefix per request to avoid repeated full prompts",
    )
    parser.add_argument(
        "--require-overlap",
        type=int,
        default=0,
        help="Require N overlapping streams for groups with at least N clients",
    )
    parser.add_argument(
        "--require-batch-width",
        type=int,
        choices=(2, 3),
        help="Require a packed target pass of this exact width in eligible HTTP groups",
    )
    parser.add_argument(
        "--require-dflash",
        action="store_true",
        help="Require logged DFlash cycles for every HTTP request",
    )
    parser.add_argument(
        "--pi",
        action="store_true",
        help="Also run three concurrent local Pi clients once",
    )
    args = parser.parse_args(argv)
    args.url = args.url.rstrip("/")
    try:
        args.clients = [int(n) for n in args.clients.split(",")]
    except ValueError:
        parser.error("expected comma-separated integers")
    if not all(1 <= n <= 32 for n in args.clients):
        parser.error("expected 1..32 clients")
    if (
        min(args.max_tokens, args.repeat, args.timeout) <= 0
        or min(args.warmup, args.duration, args.min_prompt_tokens) < 0
    ):
        parser.error("invalid token, time or repeat setting")
    if not 0 <= args.require_overlap <= max(args.clients):
        parser.error("invalid --require-overlap for client counts")
    if args.require_batch_width and args.require_batch_width > max(args.clients):
        parser.error("not enough clients for --require-batch-width")
    if (args.require_overlap or args.require_dflash or args.require_batch_width) and not args.log:
        parser.error("stream and DFlash validation require a local --log")
    if args.pi:
        config = (
            Path(os.getenv("PI_CODING_AGENT_DIR", Path.home() / ".pi/agent"))
            / "models.json"
        )
        provider = json.loads(config.read_text())["providers"]["muse"]
        if provider["baseUrl"].rstrip("/") != args.url + "/v1":
            parser.error("Pi muse provider does not point at this gateway")
    args.context = [
        p.read_text(encoding="utf-8") for p in (args.context_file or [])
    ] or [""]
    return args


def check_group(group, args):
    if any("error" in r for r in group["rows"]):
        return "HTTP workload failed"
    if args.min_prompt_tokens and any(
        (r.get("prompt_tokens") or 0) < args.min_prompt_tokens for r in group["rows"]
    ):
        return "prompt shorter than required"
    if args.require_dflash and not all(
        r.get("dflash_cycles", 0) > 0 for r in group["rows"]
    ):
        return "missing DFlash cycles"
    if (
        args.require_overlap
        and group["clients"] >= args.require_overlap
        and (group["max_overlapping_streams"] or 0) < args.require_overlap
    ):
        return "insufficient overlapping streams"
    width = args.require_batch_width
    if width and group["clients"] >= width:
        # Each request contributes at most once to a given target pass.
        participants = sum(
            r.get(f"target_passes_b{width}", 0) > 0 for r in group["rows"]
        )
        if participants < width:
            return f"insufficient evidence for target batch width {width}"
    return None


def main(argv=None):
    args = parse_args(argv)
    engine = health(args.url)
    if not engine["alive"] or engine["busy"] or engine["queued_requests"]:
        raise SystemExit("gateway must be idle at start")
    started = time.monotonic()
    samples = [sample(args.url, args.device, engine["pid"], started)]
    errors = []
    stop = threading.Event()
    finished = threading.Event()
    groups = []

    def poll():
        try:
            row = sample(args.url, args.device, engine["pid"], started)
            samples.append(row)
            failure = fault(samples[0], row)
        except (
            OSError,
            http.client.HTTPException,
            ValueError,
            RuntimeError,
            KeyError,
        ) as exc:
            failure = f"monitor failed: {type(exc).__name__}"
        if failure:
            errors.append(failure)
            stop.set()

    def monitor():
        next_sample = started + 2
        while not finished.wait(max(0, next_sample - time.monotonic())):
            poll()
            next_sample += 2
            if stop.is_set():
                return

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    count = 0
    prefix = uuid.uuid4().hex
    begin = time.monotonic()
    try:
        while (
            count < args.repeat + args.warmup
            or time.monotonic() - begin < args.duration
        ):
            for n in args.clients:
                if stop.is_set():
                    break
                group = run_group(args, n, stop, prefix)
                group["warmup"] = count < args.warmup
                groups.append(group)
                if failure := check_group(group, args):
                    errors.append(failure)
                    stop.set()
            if stop.is_set():
                break
            count += 1
        if args.pi and not stop.is_set():
            group = run_group(args, 3, stop, prefix, pi=True)
            groups.append(group)
            if any("error" in r for r in group["rows"]):
                errors.append("Pi workload failed")
    finally:
        finished.set()
        thread.join()
        poll()
    summary = {}
    for n in args.clients:
        matched = [
            g
            for g in groups
            if g["workload"] == "http"
            and g["clients"] == n
            and not g.get("warmup")
            and all("error" not in r for r in g["rows"])
        ]
        summary[n] = summarize([r for group in matched for r in group["rows"]])
        summary[n]["completion_tok_s"] = percentiles(
            g["completion_tok_s"] for g in matched
        )
    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "engine": {
            k: engine[k]
            for k in (
                "mode",
                "kv_mode",
                "capacity",
                "chunk",
                "kv_cache_ram_mib",
                "kv_cache_vram_mib",
                "kv_cache_max_sessions",
                "assistant",
                "spec_draft_sampling",
                "draft_block",
                "adapter",
            )
            if k in engine
        },
        "slots": engine.get("batch_slots", 1),
        "max_tokens": args.max_tokens,
        "min_prompt_tokens": args.min_prompt_tokens,
        "cold": args.cold,
        "require_dflash": args.require_dflash,
        "require_overlap": args.require_overlap,
        "require_batch_width": args.require_batch_width,
        "groups": groups,
        "samples": samples,
        "errors": errors,
        "summary": summary,
    }
    data = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(data + "\n")
    else:
        print(data)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
