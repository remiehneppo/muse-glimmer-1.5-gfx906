"""Exercise cancellation on a running, idle three-slot gateway using only probe IDs."""

import argparse
import concurrent.futures
import json
import threading
import time
import uuid

from .bench_multi import DEVICE, MODEL, fault, health, read_stream, request, sample


def verify(url):
    before = health(url)
    if before.get("batch_slots") != 3 or before["busy"] or before["queued_requests"]:
        raise RuntimeError("expected an idle three-slot gateway")
    started = time.monotonic()
    initial = sample(url, DEVICE, before["pid"], started)
    prefix = "cancel_" + uuid.uuid4().hex
    stop = threading.Event()

    def generate(i):
        ident = f"{prefix}_{i}"
        payload = {
            "model": MODEL,
            "messages": [
                {"role": "user", "content": f"Count from {i} to 5000 in words."}
            ],
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": 0,
            "max_tokens": 128 if i != 3 else 16,
            "session_id": ident,
        }
        with request(
            url, "/v1/chat/completions", 120, payload=payload, ident=ident
        ) as stream:
            return read_stream(stream, time.monotonic(), stop)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        turns = [pool.submit(generate, i) for i in range(3)]
        while True:
            current = sample(url, DEVICE, before["pid"], started)
            if error := fault(initial, current):
                stop.set()
                raise RuntimeError(error)
            if current.get("muse_dflash_active_slots") == 3:
                break
            if any(t.done() for t in turns) or time.monotonic() - started > 60:
                raise RuntimeError("three DFlash streams did not overlap")
            time.sleep(0.05)
        cancel_start = time.monotonic()
        with request(url, f"/v1/requests/{prefix}_1/cancel", 5, payload={}) as stream:
            if not json.load(stream)["cancelled"]:
                raise RuntimeError("cancel rejected")
        turns.append(pool.submit(generate, 3))
        try:
            turns[1].result(timeout=10)
        except RuntimeError:
            # A cancelled SSE response may terminate without usage or [DONE].
            pass
        cancel_ms = 1000 * (time.monotonic() - cancel_start)
        survivors = [turns[i].result()["completion_tokens"] for i in (0, 2, 3)]
    final = sample(url, DEVICE, before["pid"], started)
    if error := fault(initial, final):
        raise RuntimeError(error)
    if (
        final["muse_requests_cancelled_total"]
        != initial["muse_requests_cancelled_total"] + 1
    ):
        raise RuntimeError("unexpected cancellation count")
    if final["muse_requests_failed_total"] != initial["muse_requests_failed_total"]:
        raise RuntimeError("native request failed")
    if survivors != [128, 128, 16] or health(url)["pid"] != before["pid"]:
        raise RuntimeError("unexpected survivor generation or worker restart")
    return {
        "cancel_to_stream_end_ms": round(cancel_ms, 3),
        "survivor_tokens": survivors,
        "dflash_active_at_cancel": 3,
        "worker_unchanged": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    print(json.dumps(verify(parser.parse_args().url.rstrip("/")), indent=2))
