"""Check same-session FIFO and independent admission on an idle P21 server."""

import argparse
import concurrent.futures
import json
import threading
import time
import uuid

from .bench_multi import MODEL, health, read_stream, request


def verify(url):
    before = health(url)
    if before.get("batch_slots") != 3 or before["busy"] or before["queued_requests"]:
        raise RuntimeError("expected an idle three-slot gateway")
    prefix = "fifo_" + uuid.uuid4().hex
    stop = threading.Event()

    def generate(i):
        ident = f"{prefix}_{i}"
        payload = {
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": f"List all numbers from {i} to 5000 in words.",
                }
            ],
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": 0,
            "max_tokens": 192 if i == 0 else 32,
            "session_id": prefix if i < 2 else ident,
        }
        with request(
            url, "/v1/chat/completions", 120, payload=payload, ident=ident
        ) as stream:
            return read_stream(stream, time.monotonic(), stop)["completion_tokens"]

    def observe(active, queued):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            state = health(url)
            if state["pid"] != before["pid"]:
                raise RuntimeError("worker restarted")
            if state["active_slots"] == active and state["queued_requests"] == queued:
                return
            if first.done():
                first.result()
                break
            time.sleep(0.025)
        raise RuntimeError(f"did not observe {active} active, {queued} queued")

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        first = pool.submit(generate, 0)
        observe(1, 0)
        second = pool.submit(generate, 1)
        observe(1, 1)
        others = [pool.submit(generate, i) for i in (2, 3)]
        observe(3, 1)
        independent = [task.result() for task in others]
        if first.done() or second.done():
            raise RuntimeError(
                "independent requests did not finish before the long request"
            )
        tokens = [first.result(), second.result(), *independent]
    final = health(url)
    if final["pid"] != before["pid"] or tokens != [192, 32, 32, 32]:
        raise RuntimeError("unexpected worker or token count")
    return {"active_slots": 3, "queued_same_session": 1, "completion_tokens": tokens}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    print(json.dumps(verify(parser.parse_args().url.rstrip("/")), indent=2))
