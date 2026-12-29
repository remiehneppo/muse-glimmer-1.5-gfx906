"""Time loopback Chat SSE and the embedded JSONL worker on the same clock."""

import asyncio
import hashlib
import json
import os
import secrets
import socket
import time
from pathlib import Path

from .bench_longctx import digest
from .report_p18_integration import validate_gateway
from .server import (
    ApiKeyAuth,
    EngineConfig,
    MetaAtemTemplate,
    MuseServeBackend,
    create_app,
    load_tokenizer,
)


def ms(start):
    return round((time.perf_counter() - start) * 1000, 3)


class PinnedTemplate(MetaAtemTemplate):
    def render(self, messages, **kwargs):
        return super().render(messages, current_date="2026-12-29", **kwargs)


class TimedBackend(MuseServeBackend):
    async def stream_generate(self, **kwargs):
        row = self.rows[kwargs["request_id"]]
        start = row["start"]
        row.update(
            prompt_sha256=digest(kwargs["ids"]), tokenizer_ms=kwargs["tokenizer_ms"]
        )
        async for kind, val in super().stream_generate(**kwargs):
            if kind == "token" and "first_jsonl_ms" not in row:
                row["first_jsonl_ms"] = ms(start)
            if kind == "final":
                row.update(
                    final_jsonl_ms=ms(start),
                    cancelled=val.cancelled,
                    output_sha256=digest(val.out_ids),
                    queue_ms=self.queue_ms,
                )
                for key in (
                    "ttft_ms",
                    "decode_ms",
                    "prompt_tokens",
                    "cached_tokens",
                    "prefill_tokens_run",
                    "generated_tokens",
                    "save_ms",
                    "restore_ms",
                    "cache_bytes",
                    "vram_cache_bytes",
                    "vram_hits",
                    "ram_hits",
                    "evictions",
                    "vram_demotions",
                    "pipe_write_ms",
                    "json_encode_ms",
                ):
                    if key in val.stats:
                        row[key] = val.stats[key]
            yield kind, val


async def replay(client, backend, keys):
    def headers(ws):
        return {"Authorization": "Bearer " + keys[ws]}

    async def turn(name, ws="a", tag="same", limit=192):
        prompt = (
            f"Batch {tag}. "
            + "Read the following list. "
            + "red blue green yellow " * 128
        )
        prompt += "What is the first color in the list? Answer with one word."
        body = {
            "messages": [{"role": "user", "content": prompt}],
            "model": "muse",
            "stream": True,
            "stream_options": {"include_usage": True},
            "session_id": "shared",
            "reasoning_effort": "low",
            "max_tokens": limit,
            "temperature": 0,
        }
        start = time.perf_counter()
        row = backend.rows[name] = {"start": start}
        pieces = []
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            json=body,
            headers={**headers(ws), "X-Request-Id": name},
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    row["done_ms"] = ms(start)
                    break
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError(event["error"]["type"])
                row.setdefault("first_sse_ms", ms(start))
                for choice in event["choices"]:
                    content = choice["delta"].get("content")
                    if content:
                        row.setdefault("content_ms", ms(start))
                        pieces.append(content)
        row.pop("start")
        row["content_sha256"] = hashlib.sha256("".join(pieces).encode()).hexdigest()
        return row

    await turn("warmup", tag="warm", limit=1)
    await turn("cold")
    await turn("repeat")
    await turn("isolated", "b")
    await turn("restore")
    for i in range(4):
        await turn(f"pressure{i}", tag=str(i), limit=1)
    await turn("revisit")
    active = asyncio.create_task(turn("interrupt", tag="cancel", limit=256))
    async with asyncio.timeout(15):
        while "first_jsonl_ms" not in backend.rows.get("interrupt", {}):
            if active.done():
                await active
                raise RuntimeError("generation stopped before cancel")
            await asyncio.sleep(0.005)
    path = "/v1/requests/interrupt/cancel"
    other = await client.post(path, headers=headers("b"))
    queued = asyncio.create_task(turn("recovery"))
    async with asyncio.timeout(5):
        while not backend.metrics_dict(0)["queued_requests"]:
            if queued.done():
                await queued
                raise RuntimeError("missed queued request")
            await asyncio.sleep(0.005)
    start = time.perf_counter()
    owner = await client.post(path, headers=headers("a"))
    await active
    latency = ms(start)
    await queued
    return {
        "other_status": other.status_code,
        "owner_status": owner.status_code,
        "cancel_to_done_ms": latency,
        "restarts": backend.metrics.subprocess_restarts_total,
    }


async def main():
    import httpx
    import uvicorn

    os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)
    config = EngineConfig(
        capacity=2048,
        chunk=512,
        warmup=True,
        adaptive_split_k=True,
        kv_cache_ram_mib=128,
        kv_cache_vram_mib=128,
        kv_cache_max_sessions=3,
    )
    backend = TimedBackend(config)
    backend.rows = {}
    keys = {ws: secrets.token_hex(16) for ws in ("a", "b")}
    app = create_app(
        backend=backend,
        tokenizer=load_tokenizer(Path(".local/target/tokenizer.json")),
        chat_template=PinnedTemplate(),
        auth=ApiKeyAuth({v: k for k, v in keys.items()}),
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(
            uvicorn.Config(app, log_level="error", access_log=False)
        )
        worker = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if worker.done():
                    await worker
                    raise RuntimeError("server startup failed")
                await asyncio.sleep(0.02)
            async with httpx.AsyncClient(
                base_url=url, trust_env=False, timeout=30
            ) as client:
                checks = await replay(client, backend, keys)
        finally:
            server.should_exit = True
            await worker
    validate_gateway(backend.rows, checks)
    print(
        json.dumps(
            {"command": config.build_command(), "checks": checks, "rows": backend.rows},
            indent=1,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
