"""Tests for tools/server.py OpenAI gateway, ATEM template, streaming, auth, and SIGUSR1 cancel."""

from __future__ import annotations

import asyncio
import json
import signal
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from typing import Any, ClassVar

try:
    import httpx
    from fastapi.testclient import TestClient

    from tools import server

    SERVER_DEPS_AVAILABLE = True
except ImportError:
    SERVER_DEPS_AVAILABLE = False

try:
    import openai
    from openai.types.responses import Response as OpenAIResponse

    OPENAI_SDK_AVAILABLE = True
except ImportError:
    OPENAI_SDK_AVAILABLE = False


class _Enc:
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids


class FakeTokenizer:
    """Byte-level reversible mock tokenizer supporting ATEM special tokens."""

    SPECIALS: ClassVar = {
        "<|begin_of_text|>": 200000,
        "<|end_of_text|>": 200001,
        "<|start|>": 200002,
        "<|message|>": 200003,
        "<|eom|>": 200004,
        "<|eot|>": 200008,
        "<|patch|>": 200092,
    }
    INV_SPECIALS: ClassVar = {v: k for k, v in SPECIALS.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> _Enc:
        del add_special_tokens
        ids: list[int] = []
        i = 0
        while i < len(text):
            matched = None
            for sp, tid in self.SPECIALS.items():
                if text.startswith(sp, i):
                    matched = (sp, tid)
                    break
            if matched is not None:
                ids.append(matched[1])
                i += len(matched[0])
            else:
                ids.extend(text[i].encode("utf-8"))
                i += 1
        return _Enc(ids)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out: list[str] = []
        buf = bytearray()

        def flush() -> None:
            if buf:
                out.append(buf.decode("utf-8", errors="replace"))
                buf.clear()

        for tid in ids:
            if tid in self.INV_SPECIALS:
                flush()
                if not skip_special_tokens:
                    out.append(self.INV_SPECIALS[tid])
            elif 0 <= tid <= 255:
                buf.append(tid)
        flush()
        return "".join(out)

    def id_to_token(self, tid: int) -> str | None:
        return self.INV_SPECIALS.get(tid)

    def token_to_id(self, token: str) -> int | None:
        return self.SPECIALS.get(token)


FAKE_MUSE_RUN_SCRIPT = textwrap.dedent(
    """\
    import json
    import signal
    import sys
    import time

    cancel_flag = False
    log_path = None
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == "--model" and i + 1 < len(args):
            log_path = args[i + 1]

    def on_usr1(_signum, _frame):
        global cancel_flag
        cancel_flag = True

    signal.signal(signal.SIGUSR1, on_usr1)

    if log_path:
        with open(log_path + ".argv.json", "w", encoding="utf-8") as f:
            json.dump(args, f)

    SPECIALS = {
        "<|begin_of_text|>": 200000,
        "<|end_of_text|>": 200001,
        "<|start|>": 200002,
        "<|message|>": 200003,
        "<|eom|>": 200004,
        "<|eot|>": 200008,
        "<|patch|>": 200092,
    }
    INV = {v: k for k, v in SPECIALS.items()}

    def enc(text):
        ids = []
        i = 0
        while i < len(text):
            m = None
            for sp, tid in SPECIALS.items():
                if text.startswith(sp, i):
                    m = (sp, tid)
                    break
            if m:
                ids.append(m[1])
                i += len(m[0])
            else:
                ids.extend(text[i].encode("utf-8"))
                i += 1
        return ids

    def dec(ids):
        out = []
        buf = bytearray()
        for t in ids:
            if t in INV:
                if buf:
                    out.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                out.append(INV[t])
            elif 0 <= t <= 255:
                buf.append(t)
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)

    evictions = 0
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        cancel_flag = False
        rid = req["request_id"]
        if req.get("trace_layers"):
            print(json.dumps({"event":"layers", "request_id":rid, "phase":"decode",
                              "pos":42, "rows":1, "layers":[{"layer":0, "gpu_us":12.5}]},
                             separators=(",", ":")), file=sys.stderr, flush=True)
        if log_path:
            with open(log_path + ".requests.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(req) + "\\n")

        prompt = dec(req["ids"])
        if "TRIGGER_CRASH" in prompt:
            sys.exit(1)
        if "TRIGGER_ERROR" in prompt:
            sys.stdout.write(json.dumps({"error": "simulated failure", "request_id": rid}) + "\\n")
            sys.stdout.flush()
            continue

        delay = 0.0
        if "SLOW_CANCEL" in prompt:
            reply = "to=user<|message|>" + ("word " * 120) + "<|eot|>"
            delay = 0.03
        elif "TOOL_TEST" in prompt and "TOOL_RESULT_TURN" not in prompt:
            reply = (
                "to=self<|message|>Need weather for Hanoi.<|eom|>"
                "<|start|>assistant to=get_weather<|message|>"
                "<atem:function_calls>\\n"
                '<atem:invoke name="get_weather">\\n'
                '<atem:parameter name="city">Hanoi</atem:parameter>\\n'
                '<atem:parameter name="days">3</atem:parameter>\\n'
                '<atem:parameter name="detailed">true</atem:parameter>\\n'
                "</atem:invoke>\\n"
                "</atem:function_calls><|eot|>"
            )
        elif "FOLLOWUP_TURN" in prompt:
            if "ALPHA_SECRET" in prompt:
                reply = "to=self<|message|>secret thought<|eom|><|start|>assistant to=user<|message|>remembered ALPHA_SECRET<|eot|>"
            else:
                reply = "to=user<|message|>missing history<|eot|>"
        elif "TOOL_RESULT_TURN" in prompt:
            if "sunny 28C" in prompt:
                reply = "to=user<|message|>It is sunny 28C in Hanoi.<|eot|>"
            else:
                reply = "to=user<|message|>no tool output<|eot|>"
        else:
            reply = (
                "to=self<|message|>private reasoning must stay hidden<|eom|>"
                "<|start|>assistant to=user<|message|>Hello from Muse!<|eot|>"
            )

        out_ids = []
        toks = enc(reply)
        for tok in toks:
            if cancel_flag:
                break
            if req.get("stream"):
                sys.stdout.write(json.dumps({"token": tok, "request_id": rid, "ack": req.get("token_ack", False)}) + "\\n")
                sys.stdout.flush()
            out_ids.append(tok)
            if req.get("token_ack") and sys.stdin.readline().strip() != "next":
                break
            if delay:
                time.sleep(delay)

        evictions += 1
        final = {
            "mode": "grouped",
            "capacity": 8192,
            "chunk": 128,
            "prompt_tokens": len(req["ids"]),
            "prefill_tokens_run": len(req["ids"]),
            "generated_tokens": len(out_ids),
            "cold_start_ms": 10.0,
            "ttft_ms": 12.5,
            "prefill_tok_s": 350.0,
            "decode_ms": 50.0,
            "decode_tok_s": 29.5,
            "decode_p50_ms": 33.8,
            "decode_p95_ms": 34.5,
            "graph_captures": 1,
            "graph_replays": len(out_ids),
            "launches_per_decode_step": 1,
            "peak_vram_mib": 14100,
            "total_vram_mib": 32768,
            "out_ids": out_ids,
            "cache_bytes": 4096,
            "evictions": evictions,
            "save_ms": 1.25,
            "restore_ms": 0.75,
            "request_id": rid,
        }
        sys.stdout.write(json.dumps(final) + "\\n")
        sys.stdout.flush()
    """
)


def _mock_reply_for_prompt(prompt: str) -> tuple[str, float]:
    if "SLOW_CANCEL" in prompt:
        return "to=user<|message|>" + ("word " * 120) + "<|eot|>", 0.03
    if "TOOL_TEST" in prompt and "TOOL_RESULT_TURN" not in prompt:
        return (
            "to=self<|message|>Need weather for Hanoi.<|eom|>"
            "<|start|>assistant to=get_weather<|message|>"
            "<atem:function_calls>\n"
            '<atem:invoke name="get_weather">\n'
            '<atem:parameter name="city">Hanoi</atem:parameter>\n'
            '<atem:parameter name="days">3</atem:parameter>\n'
            '<atem:parameter name="detailed">true</atem:parameter>\n'
            "</atem:invoke>\n"
            "</atem:function_calls><|eot|>",
            0.0,
        )
    if "FOLLOWUP_TURN" in prompt:
        if "ALPHA_SECRET" in prompt:
            return (
                "to=self<|message|>secret thought<|eom|>"
                "<|start|>assistant to=user<|message|>remembered ALPHA_SECRET<|eot|>",
                0.0,
            )
        return "to=user<|message|>missing history<|eot|>", 0.0
    if "TOOL_RESULT_TURN" in prompt:
        if "sunny 28C" in prompt:
            return "to=user<|message|>It is sunny 28C in Hanoi.<|eot|>", 0.0
        return "to=user<|message|>no tool output<|eot|>", 0.0
    return (
        "to=self<|message|>private reasoning must stay hidden<|eom|>"
        "<|start|>assistant to=user<|message|>Hello from Muse!<|eot|>",
        0.0,
    )


class InMemoryBackend:
    """In-memory `GenerationBackend` test double sharing `serve_backend` telemetry helpers."""

    def __init__(self, config: Any, tokenizer: Any | None = None) -> None:
        import collections as _collections

        self.config = config
        self.tokenizer = tokenizer or FakeTokenizer()
        self.metrics = server.MetricsSnapshot()
        self.recent_requests: Any = _collections.deque(maxlen=200)
        self.recorded_requests: list[dict[str, Any]] = []
        self.tokenizer_ms = 0.0
        self.queue_ms = 0.0
        self.suffix_ms = 0.0
        self._alive = False
        self._evictions = 0
        self._lock = asyncio.Lock()
        self._active_request_id: str | None = None
        self._active_workspace_id: str | None = None
        self._cancel_requested: set[str] = set()
        self._queued_requests = 0
        self._active_meta: dict[str, Any] | None = None

    def start(self) -> None:
        self._alive = True

    def stop(self) -> None:
        self._alive = False

    def is_alive(self) -> bool:
        return self._alive

    def has_active_request(self) -> bool:
        return self._active_request_id is not None

    def active_request_snapshot(self) -> dict[str, Any] | None:
        meta = self._active_meta
        if meta is None:
            return None
        return {
            "request_id": meta["request_id"],
            "endpoint": meta["endpoint"],
            "session_id": meta["session_id"],
            "workspace_id": meta["workspace_id"],
            "model": meta["model"],
            "phase": meta["phase"],
            "prompt_tokens": int(meta["prompt_tokens"]),
            "generated_tokens": int(meta["generated_tokens"]),
            "elapsed_ms": 1.0,
            "live_ttft_ms": 1.0 if meta["generated_tokens"] > 0 else None,
            "live_tok_s": 29.5 if meta["generated_tokens"] > 1 else 0.0,
        }

    def cancel_request(self, request_id: str, workspace_id: str | None = None) -> bool:
        if self._active_request_id != request_id:
            return False
        if workspace_id is not None and self._active_workspace_id != workspace_id:
            return False
        self._cancel_requested.add(request_id)
        return True

    async def stream_generate(
        self,
        *,
        ids: list[int],
        max_tokens: int,
        temp: float,
        top_k: int,
        top_p: float,
        seed: int,
        request_id: str,
        session_id: str,
        workspace_id: str,
        rgb: bytes = b"",
        is_disconnected: Any = None,
        tokenizer_ms: float = 0.0,
        endpoint: str = "internal",
        model_name: str = "",
        text_stops: bool = False,
    ) -> Any:
        del is_disconnected
        server.validate_safe_id(request_id, "request_id")
        server.validate_safe_id(session_id, "session_id")
        server.validate_safe_id(workspace_id, "workspace_id")
        if not ids:
            raise server.ValidationError("prompt ids cannot be empty")
        if max_tokens < 1:
            raise server.ValidationError("max_tokens must be >= 1")
        if len(ids) >= self.config.capacity:
            raise server.ValidationError("context overflow")
        max_tokens = min(max_tokens, self.config.capacity - len(ids))

        req = {
            "ids": list(ids),
            "rgb": rgb,
            "max_tokens": max_tokens,
            "temp": float(temp),
            "top_k": int(top_k),
            "top_p": float(top_p),
            "seed": int(seed),
            "request_id": request_id,
            "session_id": session_id,
            "workspace_id": workspace_id,
            "stream": True,
        }
        queued_at = time.perf_counter()
        self.metrics.requests_total += 1
        self._queued_requests += 1
        async with self._lock:
            queue_ms = (time.perf_counter() - queued_at) * 1000
            self._queued_requests -= 1
            self.start()
            self._active_request_id = request_id
            self._active_workspace_id = workspace_id
            self._active_meta = {
                "request_id": request_id,
                "endpoint": endpoint,
                "session_id": session_id,
                "workspace_id": workspace_id,
                "model": model_name,
                "phase": "prefilling",
                "prompt_tokens": len(ids),
                "generated_tokens": 0,
            }
            try:
                self.recorded_requests.append(req)
                prompt = self.tokenizer.decode(ids, skip_special_tokens=False)
                if "TRIGGER_ERROR" in prompt:
                    self.metrics.requests_failed += 1
                    self.recent_requests.appendleft(
                        server.build_request_entry(
                            request_id=request_id,
                            endpoint=endpoint,
                            session_id=session_id,
                            workspace_id=workspace_id,
                            model=model_name,
                            status="error",
                            prompt_tokens=len(ids),
                            queue_ms=queue_ms,
                            tokenizer_ms=tokenizer_ms,
                            error_message="simulated failure",
                        )
                    )
                    raise server.BackendError("simulated failure")

                reply, delay = _mock_reply_for_prompt(prompt)
                toks = self.tokenizer.encode(reply, add_special_tokens=False).ids
                out_ids: list[int] = []
                for tok in toks:
                    if request_id in self._cancel_requested:
                        break
                    self._active_meta["phase"] = "decoding"
                    self._active_meta["generated_tokens"] += 1
                    out_ids.append(tok)
                    yield "token", tok
                    if delay:
                        await asyncio.sleep(delay)

                self._evictions += 1
                final = {
                    "mode": "grouped",
                    "capacity": 8192,
                    "chunk": 512,
                    "prompt_tokens": len(ids),
                    "prefill_tokens_run": len(ids),
                    "generated_tokens": len(out_ids),
                    "cold_start_ms": 10.0,
                    "ttft_ms": 12.5,
                    "prefill_tok_s": 350.0,
                    "decode_ms": 50.0,
                    "decode_tok_s": 29.5,
                    "decode_p50_ms": 33.8,
                    "decode_p95_ms": 34.5,
                    "graph_captures": 1,
                    "graph_replays": len(out_ids),
                    "launches_per_decode_step": 1,
                    "peak_vram_mib": 14100,
                    "total_vram_mib": 32768,
                    "out_ids": out_ids,
                    "cache_bytes": 4096,
                    "evictions": self._evictions,
                    "save_ms": 1.25,
                    "restore_ms": 0.75,
                    "request_id": request_id,
                }
                self.tokenizer_ms = tokenizer_ms
                self.queue_ms = queue_ms
                self.suffix_ms = 0.0
                server.record_final_stats(self.metrics, final, prompt_fallback=len(ids))
                cancelled = request_id in self._cancel_requested
                if cancelled:
                    self.metrics.requests_cancelled += 1
                else:
                    self.metrics.requests_succeeded += 1
                self.recent_requests.appendleft(
                    server.build_request_entry(
                        request_id=request_id,
                        endpoint=endpoint,
                        session_id=session_id,
                        workspace_id=workspace_id,
                        model=model_name,
                        status="cancelled" if cancelled else "completed",
                        prompt_tokens=len(ids),
                        queue_ms=queue_ms,
                        tokenizer_ms=tokenizer_ms,
                        stats=final,
                    )
                )
                yield (
                    "final",
                    server.GenerationResult(
                        request_id=request_id,
                        out_ids=out_ids,
                        stats=final,
                        cancelled=cancelled,
                    ),
                )
            finally:
                self._cancel_requested.discard(request_id)
                self._active_request_id = None
                self._active_workspace_id = None
                self._active_meta = None

    def health(self, responses_in_ram: int) -> dict[str, Any]:
        return server.build_health(
            config=self.config,
            metrics=self.metrics,
            alive=self._alive,
            pid=99999 if self._alive else None,
            busy=self._active_request_id is not None,
            queued=self._queued_requests,
            responses_in_ram=responses_in_ram,
        )

    def metrics_dict(self, responses_in_ram: int) -> dict[str, Any]:
        return server.build_metrics_dict(
            config=self.config,
            metrics=self.metrics,
            alive=self._alive,
            active=self._active_request_id is not None,
            queued=self._queued_requests,
            tokenizer_ms=self.tokenizer_ms,
            queue_ms=self.queue_ms,
            suffix_ms=self.suffix_ms,
            responses_in_ram=responses_in_ram,
        )

    def metrics_prometheus(self, responses_in_ram: int) -> str:
        return server.format_metrics_prometheus(
            self.metrics_dict(responses_in_ram), self.metrics
        )


def _parse_sse_lines(raw_text: str) -> list[tuple[str | None, str]]:
    events: list[tuple[str | None, str]] = []
    cur_event: str | None = None
    data_lines: list[str] = []
    for line in raw_text.splitlines():
        if line == "":
            if data_lines:
                events.append((cur_event, "\n".join(data_lines)))
            cur_event = None
            data_lines = []
        elif line.startswith("event:"):
            cur_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].lstrip(" "))
    if data_lines:
        events.append((cur_event, "\n".join(data_lines)))
    return events


@unittest.skipUnless(
    SERVER_DEPS_AVAILABLE, "server deps (fastapi, httpx, jinja2) not installed"
)
class ServerUnitTests(unittest.TestCase):
    def test_vision_a8_opt_in(self):
        model = Path("vision.mi50")
        self.assertNotIn("--vision-a8", server.EngineConfig(vision=model).build_command())
        with self.assertRaisesRegex(ValueError, "adaptive-split-k"):
            server.EngineConfig(vision=model, vision_a8=True)
        with self.assertRaisesRegex(ValueError, "vision"):
            server.EngineConfig(vision_a8=True, adaptive_split_k=True)
        cmd = server.EngineConfig(
            vision=model, vision_a8=True, adaptive_split_k=True
        ).build_command()
        self.assertIn("--vision-a8", cmd)
        self.assertEqual(cmd[cmd.index("--vision") + 1], str(model))

    def test_p14_flags(self):
        default_cfg = server.EngineConfig()
        self.assertEqual(default_cfg.chunk, 512)
        self.assertEqual(default_cfg.chunk, server.make_arg_parser().parse_args([]).chunk)
        self.assertIsInstance(InMemoryBackend(default_cfg), server.GenerationBackend)
        self.assertIsInstance(server.MuseServeBackend(default_cfg), server.GenerationBackend)
        default = default_cfg.build_command()
        cfg = server.EngineConfig(prompt_lookup=True, agent_checkpoints=True, draft_policy="cost")
        cmd = cfg.build_command()
        for flag in ("--prompt-lookup", "--agent-checkpoints", "--draft-policy"):
            self.assertNotIn(flag, default)
            self.assertIn(flag, cmd)
        self.assertNotIn("--assistant", cmd)
        self.assertEqual(cmd[cmd.index("--draft-policy") + 1], "cost")
        self.assertEqual(cmd[cmd.index("--chunk") + 1], "512")
        self.assertEqual(cmd[cmd.index("--draft-block") + 1], "adaptive")

    def test_tail_checkpoint(self):
        flag = "--kv-cache-tail-checkpoint"
        self.assertNotIn(flag, server.EngineConfig().build_command())
        args = server.make_arg_parser().parse_args([flag])
        cfg = server.EngineConfig(kv_cache_tail_checkpoint=args.kv_cache_tail_checkpoint)
        self.assertIn(flag, cfg.build_command())
        self.assertEqual(cfg.kv_cache_checkpoint_tokens, 4096)
        with self.assertRaisesRegex(ValueError, "cache budget"):
            server.EngineConfig(kv_cache_tail_checkpoint=True, kv_cache_ram_mib=0, kv_cache_vram_mib=0)

    def test_validate_safe_id(self) -> None:
        self.assertEqual(
            server.validate_safe_id("req_abc-123", "request_id"), "req_abc-123"
        )
        for bad in ("", "has space", "a/b", "a;b", "a\nb", "a" * 129, "../etc"):
            with self.assertRaises(server.ValidationError):
                server.validate_safe_id(bad, "id")

    def test_arg_parser_cache_defaults(self) -> None:
        args = server.make_arg_parser().parse_args([])
        self.assertEqual(args.kv_cache_ram_mib, 16384)
        self.assertEqual(args.kv_cache_max_sessions, 32)
        cfg = server.EngineConfig(
            kv_cache_ram_mib=args.kv_cache_ram_mib,
            kv_cache_max_sessions=args.kv_cache_max_sessions,
        )
        cmd = cfg.build_command()
        self.assertIn("--kv-cache-ram-mib", cmd)
        self.assertIn("16384", cmd)
        self.assertIn("--kv-cache-max-sessions", cmd)
        self.assertIn("32", cmd)
        self.assertIn("--serve", cmd)
        self.assertNotIn("--assistant", cmd)
        self.assertIsNone(args.assistant)
        self.assertEqual(args.draft_block, "adaptive")

        args_df = server.make_arg_parser().parse_args(
            ["--assistant", "assistant.mi50", "--draft-block", "8"]
        )
        self.assertEqual(args_df.assistant, Path("assistant.mi50"))
        self.assertEqual(args_df.draft_block, "8")
        cmd_df = server.EngineConfig(
            assistant=args_df.assistant,
            draft_block=args_df.draft_block,
        ).build_command()
        self.assertIn("--assistant", cmd_df)
        self.assertIn("assistant.mi50", cmd_df)
        self.assertIn("--draft-block", cmd_df)
        self.assertIn("8", cmd_df)

    def test_meta_atem_template_renders_official(self) -> None:
        tools = [
            {
                "type": "function",
                "name": "get_weather",
                "description": "Lookup weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }
        ]
        messages = [
            {"role": "system", "content": "Be concise. Reasoning effort: low."},
            {"role": "user", "content": "Weather in Hanoi?"},
            {
                "role": "assistant",
                "content": "",
                "reasoning": "should never appear",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": json.dumps({"city": "Hanoi"}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "28C sunny",
            },
        ]
        candidates = []
        official = server.model_dir() / "target/chat_template.jinja"
        if official.is_file():
            candidates.append(server.MetaAtemTemplate(official))
        else:
            self.skipTest("Meta artifacts unavailable")

        for tpl in candidates:
            rendered = tpl.render(messages, tools=tools, reasoning_effort="medium")
            self.assertIn("<atem:function_calls>", rendered)
            self.assertIn('<atem:invoke name="get_weather">', rendered)
            self.assertIn(
                '<atem:parameter name="city">Hanoi</atem:parameter>', rendered
            )
            self.assertIn('<tool_output name="get_weather">', rendered)
            self.assertIn("Reasoning strength", rendered)
            self.assertNotIn("should never appear", rendered)
            self.assertTrue(rendered.endswith("<|start|>assistant"))

    def test_meta_fixture_tokens(self):
        root = Path(__file__).resolve().parents[1]
        target = server.model_dir() / "target"
        if not (target / "tokenizer.json").is_file():
            self.skipTest("Meta artifacts unavailable")
        tpl = server.MetaAtemTemplate(target / "chat_template.jinja")
        tok = server.load_tokenizer(target / "tokenizer.json")
        fixture = json.loads((root / "tests/chat.json").read_text())
        for case in fixture["cases"]:
            text = tpl.render(case["messages"], **fixture["options"])
            self.assertEqual(text, case["text"])
            self.assertEqual(
                tok.encode(text, add_special_tokens=False).ids, case["ids"]
            )

    def test_atem_stream_parser_excludes_reasoning_across_char_splits(self) -> None:
        sample = (
            "<|start|>assistant to=self<|message|>SECRET_CHAIN_OF_THOUGHT<|eom|>"
            "<|start|>assistant to=commentary<|message|>Checking now.<|eom|>"
            "<|start|>assistant to=get_weather<|message|>"
            '<atem:function_calls>\n<atem:invoke name="get_weather">\n'
            '<atem:parameter name="city">  Hanoi </atem:parameter>\n'
            '<atem:parameter name="days">3</atem:parameter>\n'
            '<atem:parameter name="detailed">false</atem:parameter>\n'
            '<atem:parameter name="extra">{"unit":"c"}</atem:parameter>\n'
            "</atem:invoke>\n</atem:function_calls><|eom|>"
            "<|start|>assistant to=user<|message|>a < b and today is sunny!<|eot|>"
        )
        schemas = {
            "get_weather": {
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "detailed": {"type": "boolean"},
                    "extra": {"type": "object"},
                }
            }
        }
        parser = server.AtemStreamParser(schemas)
        events: list[tuple[str, Any]] = []
        for ch in sample:
            events.extend(parser.feed(ch))
        events.extend(parser.finish())

        text = "".join(v for k, v in events if k == "text")
        calls = [v for k, v in events if k == "tool_call"]
        self.assertNotIn("SECRET_CHAIN_OF_THOUGHT", text)
        self.assertEqual(text, "a < b and today is sunny!")
        self.assertEqual(
            "".join(v for k, v in events if k == "commentary"), "Checking now."
        )
        self.assertEqual(len(calls), 1)
        args = json.loads(calls[0].arguments)
        self.assertEqual(args["city"], "  Hanoi ")
        self.assertEqual(args["days"], 3)
        self.assertIs(args["detailed"], False)
        self.assertEqual(args["extra"], {"unit": "c"})

    def test_atem_stream_parser_excludes_tool_calls_in_self(self) -> None:
        sample = (
            'to=self<|message|><atem:function_calls><atem:invoke name="bad"></atem:invoke>'
            "</atem:function_calls><|eom|>"
            "<|start|>assistant to=user<|message|>Safe answer<|eot|>"
        )
        parser = server.AtemStreamParser()
        events = parser.feed(sample) + parser.finish()
        self.assertEqual([v for k, v in events if k == "tool_call"], [])
        self.assertEqual("".join(v for k, v in events if k == "text"), "Safe answer")

    def test_atem_stream_parser_plain_text_no_header(self) -> None:
        parser = server.AtemStreamParser()
        events = parser.feed("today is nice") + parser.finish()
        self.assertEqual("".join(v for k, v in events if k == "text"), "today is nice")

    def test_response_store_lru_and_workspace_isolation(self) -> None:
        store = server.ResponseStore(max_entries=2)
        for idx, ws in ((1, "ws_a"), (2, "ws_a"), (3, "ws_b")):
            store.put(
                server.StoredResponse(
                    response_id=f"resp_{idx}",
                    workspace_id=ws,
                    session_id=f"sess_{idx}",
                    messages=[],
                    response_obj={"id": f"resp_{idx}"},
                    created_at=time.time(),
                )
            )
        self.assertEqual(len(store), 2)
        self.assertIsNone(store.get("resp_1", "ws_a"))
        self.assertIsNotNone(store.get("resp_2", "ws_a"))
        self.assertIsNone(store.get("resp_2", "ws_b"))
        self.assertIsNotNone(store.get("resp_3", "ws_b"))

    def test_response_store_byte_cap_evicts_lru(self) -> None:
        store = server.ResponseStore(max_entries=10, max_bytes=200)
        for idx in range(1, 6):
            store.put(server.StoredResponse(response_id=f"r{idx}", workspace_id="ws", session_id="s", messages=[{"role": "user", "content": "x" * 40}], response_obj={"id": f"r{idx}"}, created_at=time.time()))
        self.assertLessEqual(store._total_bytes, 200)
        self.assertIsNone(store.get("r1", "ws"))

    def test_atem_parser_plain_assistant_variants(self) -> None:
        for txt in ("assistant to the manager", "assistant"):
            parser = server.AtemStreamParser()
            ev = parser.feed(txt) + parser.finish()
            self.assertEqual("".join(v for k, v in ev if k == "text"), txt)

    def test_subtask_1b1_prose_with_atem_close_preserved(self) -> None:
        open_tag = server.ATEM_OPEN
        close_tag = server.ATEM_CLOSE
        for suffix in ("", " < |eot|>"):
            parser = server.AtemStreamParser()
            ev = parser.feed(open_tag + "hello prose" + close_tag + suffix) + parser.finish()
            self.assertEqual(ev, [("text", open_tag + "hello prose" + close_tag + suffix)])
        parser = server.AtemStreamParser()
        ev = parser.feed("to=commentary< |message|>note" + open_tag)
        ev.extend(parser.feed("oops" + close_tag))
        ev.extend(parser.finish())
        # Even if the header prefix is flushed as text, the prose block must
        # be preserved as text (not dropped) when parsed in atem state.
        self.assertTrue(any(open_tag + "oops" + close_tag == str(v) for _, v in ev))
        self.assertFalse(any(k == "tool_call" for k, _ in ev))

    def test_subtask_1b1_inner_literal_close_in_parameter(self) -> None:
        close = chr(60) + "/" + "atem:" + "function_calls>"
        open_tag = chr(60) + "atem:" + "function_calls>"
        param_close = chr(60) + "/" + "atem:parameter>"
        sample = open_tag + '<atem:invoke name="greet"><atem:parameter name="x">v' + close + "more" + param_close + chr(60) + "/" + "atem:invoke>" + close
        parser = server.AtemStreamParser()
        ev = []
        for ch in sample:
            ev.extend(parser.feed(ch))
        ev.extend(parser.finish())
        calls = [v for k, v in ev if k == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(json.loads(calls[0].arguments)["x"], "v" + close + "more")

    def test_subtask_1b1_namespaced_and_coerce(self) -> None:
        schemas = {"read": {"properties": {"q": {"type": "string"}, "n": {"type": "number"}}}}
        def make(name: str) -> str:
            return (server.ATEM_OPEN + '<atem:invoke name="' + name + '"><atem:parameter name="q">hi</atem:parameter></atem:invoke>' + server.ATEM_CLOSE)
        for nm in ("read.read", "functions.read", "default.read", "tools.read"):
            calls = server.parse_atem_tool_calls(make(nm), schemas)
            self.assertEqual(len(calls), 1, nm)
            self.assertEqual(calls[0].name, "read", nm)
        calls = server.parse_atem_tool_calls(make("other.read"), schemas)
        self.assertEqual(calls[0].name, "other.read")
        self.assertEqual(server._coerce_param_value("null", {"anyOf": [{"type": "null"}, {"type": "integer"}]}), None)
        self.assertEqual(server._coerce_param_value("42", {"anyOf": [{"type": "null"}, {"type": "integer"}]}), 42)
        self.assertEqual(server._coerce_param_value("3.5", {"oneOf": [{"type": "string"}, {"type": "number"}]}), 3.5)
        self.assertEqual(server._coerce_param_value("hello", {"oneOf": [{"type": "null"}, {"type": "string"}]}), "hello")
        self.assertEqual(server._coerce_param_value("NaN", {"type": "number"}), "NaN")
        self.assertEqual(server._coerce_param_value("inf", {"type": "number"}), "inf")
        self.assertEqual(server._coerce_param_value("1.5", {"type": "number"}), 1.5)
        obj_calls = server.parse_atem_tool_calls(server.ATEM_OPEN + '<atem:invoke name="read"><atem:parameter name="q">{"a": NaN}</atem:parameter></atem:invoke>' + server.ATEM_CLOSE, {})
        self.assertEqual(json.loads(obj_calls[0].arguments, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x))), {"q": {"a": "nan"}})

    def test_subtask_1b1_header_and_validation(self) -> None:
        parser = server.AtemStreamParser()
        ev = parser.feed("to=") + parser.finish()
        self.assertEqual(ev, [("text", "to=")])
        parser = server.AtemStreamParser()
        ev = parser.feed("assistant<foo>") + parser.finish()
        self.assertEqual(ev, [("text", "assistant<foo>")])
        self.assertTrue(issubclass(server.ValidationError, ValueError))
        with self.assertRaises(server.ValidationError):
            server.normalize_tools([{"type": "namespace", "name": 123, "tools": []}])
        with self.assertRaises(server.ValidationError):
            server.normalize_tools([{"type": "namespace", "name": "ns", "tools": "bad"}])
        with self.assertRaises(server.ValidationError):
            server._resolve_tool_choice(None, {"type": "allowed_tools", "tools": "bad"})
        out = server._normalize_messages_for_template([{"role": "assistant", "content": "hi", "recipient": "self", "reasoning": "r", "end_turn": True, "name": 123, "tool_call_id": "t1", "timestamp": 123}])
        self.assertEqual(out, [{"role": "assistant", "content": "hi", "tool_call_id": "t1"}])
        out = server._normalize_messages_for_template([{"role": "assistant", "content": "hi", "recipient": "commentary", "timestamp": "2026-01-01"}])
        self.assertEqual(out[0]["recipient"], "commentary")
        with self.assertRaises(server.ValidationError):
            server._normalize_messages_for_template([{"role": "assistant", "content": "", "tool_calls": "bad"}])
        with self.assertRaises(server.ValidationError):
            server.responses_input_to_messages([{"role": "user", "content": "hi", "tool_calls": "bad"}])
        out = server.responses_input_to_messages("hi", prior_messages=[{"role": "assistant", "content": "", "tool_calls": "bad"}])
        self.assertEqual(out[0]["tool_calls"], "bad")
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "bad.jinja"
            bad.write_text("{{ undefined_func() }}")
            tpl = server.MetaAtemTemplate(bad)
            with self.assertRaises(server.ValidationError):
                tpl.render([{"role": "user", "content": "hi"}])

    def test_atem_parser_embedded_close_in_parameter(self) -> None:
        close = chr(60) + "/" + "atem:" + "function_calls>"
        open_tag = chr(60) + "atem:" + "function_calls>"
        param_close = chr(60) + "/" + "atem:parameter>"
        sample = "to=functions.greet" + chr(60) + "|eot|>" + "\n" + open_tag + '<atem:invoke name="greet"><atem:parameter name="x">v' + close + "more" + param_close + chr(60) + "/" + "atem:invoke>" + close
        parser = server.AtemStreamParser()
        ev = parser.feed(sample) + parser.finish()
        calls = [v for k, v in ev if k == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertIn("more", str(calls[0]))

    def test_responses_preserves_developer_across_turns(self) -> None:
        m1 = server.responses_input_to_messages("hi", instructions=None, prior_messages=[{"role": "developer", "content": "DEV"}])
        self.assertEqual(m1[0], {"role": "developer", "content": "DEV"})
        m2 = server.responses_input_to_messages("two", instructions="NEW", prior_messages=m1)
        self.assertIn({"role": "developer", "content": "DEV"}, m2)
        m3 = server.responses_input_to_messages("three", instructions=None, prior_messages=m2)
        self.assertIn({"role": "developer", "content": "DEV"}, m3)



@unittest.skipUnless(
    SERVER_DEPS_AVAILABLE, "server deps (fastapi, httpx, jinja2) not installed"
)
class ServerIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.root = Path(self.tmpdir.name)

        official = server.model_dir() / "target/chat_template.jinja"
        self.cfg = server.EngineConfig(
            kv_cache_ram_mib=16384,
            kv_cache_max_sessions=32,
            cancel_timeout_s=5.0,
        )
        self.backend = InMemoryBackend(self.cfg, tokenizer=FakeTokenizer())
        self.auth = server.ApiKeyAuth({"key-alpha": "ws_alpha", "key-beta": "ws_beta"})
        if not official.is_file():
            official = self.root / "fake.jinja"
            official.write_text("{{ messages|tojson }}<|start|>assistant")
        self.template = server.MetaAtemTemplate(official)
        self.app = server.create_app(
            backend=self.backend,
            tokenizer=FakeTokenizer(),
            chat_template=self.template,
            auth=self.auth,
            response_store=server.ResponseStore(max_entries=16),
            model_name="muse-test",
        )
        self.headers_a = {"Authorization": "Bearer key-alpha"}
        self.headers_b = {"x-api-key": "key-beta"}

    def test_queue_reservations_live_through_streams(self):
        async def run():
            release = asyncio.Event()
            ready = asyncio.Event()
            original = self.backend.stream_generate
            count = 0

            async def held(**kwargs):
                nonlocal count
                count += 1
                if count == 32:
                    ready.set()
                await release.wait()
                async for item in original(**kwargs):
                    yield item

            self.backend.stream_generate = held
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app),
                                         base_url="http://test") as client:
                def post(i):
                    return client.post("/v1/responses", json={"input": "hi", "stream": True},
                                       headers={**self.headers_a, "x-request-id": f"r{i}"})

                jobs = [asyncio.create_task(post(i)) for i in range(32)]
                try:
                    await asyncio.wait_for(ready.wait(), 5)
                    self.assertEqual((await asyncio.wait_for(post(0), 1)).status_code, 409)
                    self.assertEqual((await asyncio.wait_for(post(32), 1)).status_code, 429)
                finally:
                    release.set()
                    await asyncio.gather(*jobs)
                self.assertEqual((await post(0)).status_code, 200)
        asyncio.run(run())

    def test_streamed_body_limit(self):
        with TestClient(self.app) as client:
            data = b'{"input":"hello"}'
            response = client.post("/v1/responses", headers={**self.headers_a,
                "content-type": "application/json"}, content=iter([data, b" " * (16 << 20)]))
            self.assertEqual(response.status_code, 413)
            self.assertEqual(response.json()["error"]["code"], "request_too_large")

    def _read_logged_requests(self) -> list[dict[str, Any]]:
        return list(self.backend.recorded_requests)

    def test_meta_sampling_defaults_and_greedy_override(self) -> None:
        args = server.make_arg_parser().parse_args([])
        self.assertEqual((args.temp, args.top_k, args.top_p), (1.0, 64, 0.95))
        with TestClient(self.app) as client:
            for path, body in [
                ("chat/completions", {"messages": [{"role": "user", "content": "hello"}]}),
                ("responses", {"input": "hello"}),
            ]:
                for overrides, expected in [
                    ({}, (1.0, 64, 0.95)),
                    ({"temperature": 0, "top_k": 0, "top_p": 1}, (0, 0, 1)),
                ]:
                    resp = client.post(
                        f"/v1/{path}", headers=self.headers_a, json={**body, **overrides}
                    )
                    self.assertEqual(resp.status_code, 200, resp.text)
                    req = self._read_logged_requests()[-1]
                    self.assertEqual((req["temp"], req["top_k"], req["top_p"]), expected)

    def test_vision_gateway(self) -> None:
        import base64
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (8, 8), "red").save(buf, "PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        self.cfg.vision = Path("glimmer-vision.mi50")
        if not (server.model_dir() / "target/chat_template.jinja").is_file():
            self.skipTest("requires Meta template")
        with TestClient(self.app) as client:
            for path, field, kind in [
                ("chat/completions", "messages", "image_url"),
                ("responses", "input", "input_image"),
            ]:
                part = {
                    "type": kind,
                    "image_url": {"url": url} if field == "messages" else url,
                }
                payload = {
                    "model": "muse-test",
                    field: [
                        {
                            "role": "user",
                            "content": [part, {"type": "text", "text": "Color?"}],
                        }
                    ],
                }
                res = client.post("/v1/" + path, headers=self.headers_a, json=payload)
                self.assertEqual(res.status_code, 200, res.text)
                prompt = FakeTokenizer().decode(
                    self.backend.recorded_requests[-1]["ids"]
                )
                req = self.backend.recorded_requests[-1]
                self.assertEqual(req["rgb"], bytes([1,0,1,0]) + bytes([255, 0, 0]) * (28 * 28))
                first = req["ids"].index(200080)
                self.assertEqual(req["ids"][first:first+3], [200080,200092,200081])
                self.assertNotIn("base64", prompt)
                if field == "input":
                    rid = res.json()["id"]
                    stored = client.get(
                        f"/v1/responses/{rid}/input_items", headers=self.headers_a
                    )
                    self.assertIn(url, stored.text)
                    follow = client.post(
                        "/v1/responses",
                        headers=self.headers_a,
                        json={"previous_response_id": rid, "input": "Repeat"},
                    )
                    self.assertEqual(follow.status_code, 200, follow.text)
                    ids = self.backend.recorded_requests[-1]["ids"]
                    self.assertEqual(ids.count(200092), 1)
                for bad in ("http://localhost/image", "data:image/png;base64,YQ=="):
                    part["image_url"] = bad
                    res = client.post(
                        "/v1/" + path, headers=self.headers_a, json=payload
                    )
                    self.assertEqual(res.status_code, 400)

    def test_auth_chat_completions_sse_and_metrics(self) -> None:
        with TestClient(self.app) as client:
            # Missing / invalid key rejected.
            self.assertEqual(
                client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "hi"}]},
                ).status_code,
                401,
            )
            self.assertEqual(
                client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer wrong"},
                    json={"messages": [{"role": "user", "content": "hi"}]},
                ).status_code,
                401,
            )

            # Streaming Chat Completions excludes `to=self` reasoning.
            with client.stream(
                "POST",
                "/v1/chat/completions",
                headers={
                    **self.headers_a,
                    "X-Request-Id": "req_chat_1",
                    "X-Session-Id": "sess_1",
                },
                json={
                    "messages": [{"role": "user", "content": "say hello"}],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "max_tokens": 64,
                    "temperature": 0.2,
                    "top_k": 40,
                    "top_p": 0.95,
                    "seed": 42,
                },
            ) as resp:
                self.assertEqual(resp.status_code, 200)
                self.assertIn("text/event-stream", resp.headers["content-type"])
                self.assertEqual(resp.headers["x-request-id"], "req_chat_1")
                raw = resp.read().decode("utf-8")

            events = _parse_sse_lines(raw)
            self.assertEqual(events[-1][1], "[DONE]")
            chunks = [json.loads(data) for _, data in events[:-1]]
            content = "".join(
                c["choices"][0]["delta"].get("content", "")
                for c in chunks
                if c.get("choices")
            )
            self.assertEqual(content, "Hello from Muse!")
            self.assertNotIn("private reasoning", content)
            self.assertEqual(chunks[-1]["usage"]["completion_tokens"] > 0, True)

            # Verify recorded request payload forwarded to the backend port.
            reqs = self._read_logged_requests()
            self.assertEqual(len(reqs), 1)
            self.assertEqual(reqs[0]["request_id"], "req_chat_1")
            self.assertEqual(reqs[0]["session_id"], "sess_1")
            self.assertEqual(reqs[0]["workspace_id"], "ws_alpha")
            self.assertIs(reqs[0]["stream"], True)
            self.assertEqual(reqs[0]["temp"], 0.2)
            self.assertEqual(reqs[0]["top_k"], 40)
            self.assertEqual(reqs[0]["top_p"], 0.95)
            self.assertEqual(reqs[0]["seed"], 42)
            self.assertEqual(reqs[0]["max_tokens"], 64)

            # Verify authenticated health and metrics reflect cache stats from final bench JSON.
            health = client.get("/health", headers=self.headers_a).json()
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["engine"]["kv_cache_ram_mib"], 16384)
            self.assertEqual(health["engine"]["kv_cache_max_sessions"], 32)
            metrics_json = client.get("/metrics?format=json", headers=self.headers_a).json()
            self.assertEqual(metrics_json["cache_bytes"], 4096)
            self.assertEqual(metrics_json["evictions"], 1)
            self.assertEqual(metrics_json["save_ms"], 1.25)
            self.assertEqual(metrics_json["restore_ms"], 0.75)
            prom = client.get("/metrics", headers=self.headers_a).text
            self.assertIn("muse_kv_cache_bytes 4096", prom)
            self.assertIn("muse_kv_cache_evictions 1", prom)

    def test_tool_calls_roundtrip_and_responses_previous_response_id(self) -> None:
        tools = [
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                        "detailed": {"type": "boolean"},
                    },
                },
            }
        ]
        with TestClient(self.app) as client:
            # 1. Responses API tool call streaming
            with client.stream(
                "POST",
                "/v1/responses",
                headers=self.headers_a,
                json={"input": "TOOL_TEST", "tools": tools, "stream": True},
            ) as resp:
                self.assertEqual(resp.status_code, 200)
                raw = resp.read().decode("utf-8")
            events = _parse_sse_lines(raw)
            names = [e for e, _ in events]
            self.assertIn("response.created", names)
            self.assertIn("response.function_call_arguments.delta", names)
            self.assertIn("response.completed", names)
            completed = json.loads(
                next(d for e, d in events if e == "response.completed")
            )["response"]
            self.assertEqual(completed["output_text"], "")
            fc_items = [x for x in completed["output"] if x["type"] == "function_call"]
            self.assertEqual(len(fc_items), 1)
            self.assertEqual(fc_items[0]["name"], "get_weather")
            self.assertEqual(
                json.loads(fc_items[0]["arguments"]),
                {"city": "Hanoi", "days": 3, "detailed": True},
            )
            r1_id = completed["id"]
            call_id = fc_items[0]["call_id"]

            # 2. Cross-workspace previous_response_id must be rejected with 404.
            cross = client.post(
                "/v1/responses",
                headers=self.headers_b,
                json={"previous_response_id": r1_id, "input": "hello"},
            )
            self.assertEqual(cross.status_code, 404)

            # 3. Same workspace continues tool call output using previous_response_id.
            r2 = client.post(
                "/v1/responses",
                headers=self.headers_a,
                json={
                    "previous_response_id": r1_id,
                    "input": [
                        {
                            "type": "function_call_output",
                            "call_id": call_id,
                            "output": "sunny 28C",
                        },
                        {"role": "user", "content": "TOOL_RESULT_TURN"},
                    ],
                    "tools": tools,
                },
            )
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.json()["output_text"], "It is sunny 28C in Hanoi.")

            # 4. Multi-turn text memory via previous_response_id (and excludes reasoning).
            m1 = client.post(
                "/v1/responses",
                headers=self.headers_a,
                json={"input": "remember ALPHA_SECRET"},
            )
            self.assertEqual(m1.status_code, 200)
            m2 = client.post(
                "/v1/responses",
                headers=self.headers_a,
                json={
                    "previous_response_id": m1.json()["id"],
                    "input": "FOLLOWUP_TURN",
                },
            )
            self.assertEqual(m2.status_code, 200)
            self.assertEqual(m2.json()["output_text"], "remembered ALPHA_SECRET")

            # 5. GET / DELETE workspace isolation.
            self.assertEqual(
                client.get(
                    f"/v1/responses/{r1_id}", headers=self.headers_b
                ).status_code,
                404,
            )
            self.assertEqual(
                client.get(
                    f"/v1/responses/{r1_id}", headers=self.headers_a
                ).status_code,
                200,
            )
            self.assertEqual(
                client.delete(
                    f"/v1/responses/{r1_id}", headers=self.headers_a
                ).status_code,
                200,
            )
            self.assertEqual(
                client.get(
                    f"/v1/responses/{r1_id}", headers=self.headers_a
                ).status_code,
                404,
            )

    def test_unsupported_requests(self):
        with TestClient(self.app) as client:
            for payload in (
                {"input": "hi", "tools": [{"type": "web_search"}]},
                {
                    "input": [
                        {
                            "role": "user",
                            "content": [{"type": "input_image", "image_url": "x"}],
                        }
                    ]
                },
            ):
                r = client.post("/v1/responses", headers=self.headers_a, json=payload)
                self.assertEqual(r.status_code, 400, r.text)

    def test_error_line_and_sigusr1_cancel(self) -> None:
        with TestClient(self.app) as client:
            err_resp = client.post(
                "/v1/chat/completions",
                headers=self.headers_a,
                json={"messages": [{"role": "user", "content": "TRIGGER_ERROR"}]},
            )
            self.assertEqual(err_resp.status_code, 502)
            self.assertIn("simulated failure", err_resp.json()["error"]["message"])

            # Next request succeeds cleanly after backend error.
            ok_resp = client.post(
                "/v1/chat/completions",
                headers=self.headers_a,
                json={"messages": [{"role": "user", "content": "recover"}]},
            )
            self.assertEqual(ok_resp.status_code, 200)
            self.assertEqual(
                ok_resp.json()["choices"][0]["message"]["content"], "Hello from Muse!"
            )

        # Test SIGUSR1 cancellation of active generation on backend directly.
        async def _run_cancel() -> tuple[list[int], bool, list[int]]:
            self.backend.start()
            try:
                tok = FakeTokenizer()
                slow_ids = tok.encode("SLOW_CANCEL").ids
                seen: list[int] = []
                cancelled = False

                async def _trigger_cancel() -> None:
                    for _ in range(50):
                        if seen and self.backend._active_request_id == "req_slow_1":
                            self.backend.cancel_request(
                                "req_slow_1", workspace_id="ws_alpha"
                            )
                            return
                        await asyncio.sleep(0.01)

                cancel_task = asyncio.create_task(_trigger_cancel())
                async for kind, val in self.backend.stream_generate(
                    ids=slow_ids,
                    max_tokens=200,
                    temp=0.0,
                    top_k=0,
                    top_p=1.0,
                    seed=1,
                    request_id="req_slow_1",
                    session_id="sess_c",
                    workspace_id="ws_alpha",
                ):
                    if kind == "token":
                        seen.append(val)
                    elif kind == "final":
                        cancelled = val.cancelled
                await cancel_task

                # Verify serial subprocess cleanly handles a subsequent request.
                after: list[int] = []
                async for kind, val in self.backend.stream_generate(
                    ids=tok.encode("next").ids,
                    max_tokens=100,
                    temp=0.0,
                    top_k=0,
                    top_p=1.0,
                    seed=1,
                    request_id="req_after_1",
                    session_id="sess_c",
                    workspace_id="ws_alpha",
                ):
                    if kind == "final":
                        after = val.out_ids
                return seen, cancelled, after
            finally:
                self.backend.stop()

        seen, cancelled, after = asyncio.run(_run_cancel())
        self.assertTrue(cancelled)
        self.assertLess(len(seen), 500)
        self.assertGreater(len(after), 0)

    def test_serial_execution_no_overlap(self) -> None:
        async def _run_two() -> list[str]:
            self.backend.start()
            try:
                tok = FakeTokenizer()
                results: list[str] = []

                async def one(rid: str) -> None:
                    async for kind, val in self.backend.stream_generate(
                        ids=tok.encode("hi").ids,
                        max_tokens=100,
                        temp=0.0,
                        top_k=0,
                        top_p=1.0,
                        seed=1,
                        request_id=rid,
                        session_id="sess_ser",
                        tokenizer_ms=1.25 if rid == "req_ser_1" else 8.5,
                        workspace_id="ws_alpha",
                    ):
                        if kind == "final":
                            results.append(val.request_id)

                await asyncio.gather(one("req_ser_1"), one("req_ser_2"))
                return results
            finally:
                self.backend.stop()

        results = asyncio.run(_run_two())
        self.assertEqual(set(results), {"req_ser_1", "req_ser_2"})
        timings = {r["request_id"]: r["tokenizer_ms"] for r in self.backend.recent_requests}
        self.assertEqual(timings, {"req_ser_1": 1.25, "req_ser_2": 8.5})
        self.assertEqual(self.backend.tokenizer_ms, timings[results[-1]])

    def test_assistant_flags_streaming_and_tool_calls(self) -> None:
        assistant_path = self.root / "fake-assistant.mi50"
        assistant_path.write_bytes(b"placeholder")
        df_cfg = server.EngineConfig(
            assistant=assistant_path,
            adapter="meepen",
            draft_block="adaptive",
            kv_cache_ram_mib=1024,
            kv_cache_max_sessions=8,
            cancel_timeout_s=5.0,
        )
        df_backend = InMemoryBackend(df_cfg, tokenizer=FakeTokenizer())
        official = server.model_dir() / "target/chat_template.jinja"
        if not official.is_file():
            official = self.root / "fake.jinja"
            official.write_text("{{ messages|tojson }}<|start|>assistant")
        df_app = server.create_app(
            backend=df_backend,
            tokenizer=FakeTokenizer(),
            chat_template=server.MetaAtemTemplate(official),
            auth=self.auth,
            response_store=server.ResponseStore(max_entries=16),
            model_name="muse-test-df",
        )
        with TestClient(df_app) as client:
            with client.stream(
                "POST",
                "/v1/chat/completions",
                headers={**self.headers_a, "X-Request-Id": "req_df_stream"},
                json={
                    "messages": [{"role": "user", "content": "say hello"}],
                    "stream": True,
                    "max_tokens": 64,
                    "temperature": 0.0,
                },
            ) as resp:
                self.assertEqual(resp.status_code, 200)
                body = resp.read().decode("utf-8")
            deltas = []
            for _ev, data in _parse_sse_lines(body):
                if data == "[DONE]":
                    continue
                chunk = json.loads(data)
                content = chunk["choices"][0]["delta"].get("content")
                if content:
                    deltas.append(content)
            joined = "".join(deltas)
            self.assertEqual(joined, "Hello from Muse!")
            self.assertNotIn("private reasoning must stay hidden", body)

            tool_resp = client.post(
                "/v1/chat/completions",
                headers={**self.headers_a, "X-Request-Id": "req_df_tool"},
                json={
                    "messages": [{"role": "user", "content": "TOOL_TEST"}],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "description": "Get weather",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "city": {"type": "string"},
                                        "days": {"type": "integer"},
                                        "detailed": {"type": "boolean"},
                                    },
                                    "required": ["city"],
                                },
                            },
                        }
                    ],
                    "max_tokens": 128,
                    "temperature": 0.0,
                },
            )
            self.assertEqual(tool_resp.status_code, 200)
            tc = tool_resp.json()["choices"][0]["message"]["tool_calls"][0]
            self.assertEqual(tc["function"]["name"], "get_weather")
            self.assertEqual(
                json.loads(tc["function"]["arguments"]),
                {"city": "Hanoi", "days": 3, "detailed": True},
            )

    def test_vram_cache_flag_forwarded(self) -> None:
        cfg = server.EngineConfig(kv_cache_vram_mib=4096)
        cmd = cfg.build_command()
        self.assertIn("--kv-cache-vram-mib", cmd)
        self.assertEqual(cmd[cmd.index("--kv-cache-vram-mib") + 1], "4096")
        args = server.make_arg_parser().parse_args(["--kv-cache-vram-mib", "8192"])
        self.assertEqual(args.kv_cache_vram_mib, 8192)

    def test_models_error_envelope_and_cors(self) -> None:
        with TestClient(self.app) as client:
            # Models list and retrieve
            ls = client.get("/v1/models", headers=self.headers_a)
            self.assertEqual(ls.status_code, 200)
            self.assertEqual(ls.json()["data"][0]["id"], "muse-test")
            ok = client.get("/v1/models/muse-test", headers=self.headers_a)
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(ok.json()["id"], "muse-test")
            miss = client.get("/v1/models/no-such-model", headers=self.headers_a)
            self.assertEqual(miss.status_code, 404)
            body = miss.json()
            self.assertNotIn("detail", body)
            self.assertEqual(body["error"]["code"], "model_not_found")
            self.assertEqual(body["error"]["param"], "model")
            self.assertEqual(body["error"]["type"], "invalid_request_error")

            # Auth 401 unwrapped OpenAI envelope
            unauth = client.get("/v1/models")
            self.assertEqual(unauth.status_code, 401)
            self.assertNotIn("detail", unauth.json())
            self.assertEqual(unauth.json()["error"]["type"], "authentication_error")
            self.assertEqual(unauth.json()["error"]["code"], "missing_api_key")

            bad_auth = client.get("/v1/models", headers={"Authorization": "Bearer nope"})
            self.assertEqual(bad_auth.status_code, 401)
            self.assertEqual(bad_auth.json()["error"]["code"], "invalid_api_key")

            # Pydantic validation error -> HTTP 400 OpenAI envelope
            bad_req = client.post(
                "/v1/chat/completions",
                headers=self.headers_a,
                json={"messages": [{"role": "user", "content": "hi"}], "temperature": -1},
            )
            self.assertEqual(bad_req.status_code, 400)
            self.assertNotIn("detail", bad_req.json())
            self.assertEqual(bad_req.json()["error"]["type"], "invalid_request_error")
            self.assertEqual(bad_req.json()["error"]["param"], "temperature")
            self.assertEqual(bad_req.json()["error"]["code"], "invalid_value")

            # ValidationError n != 1 and logprobs=True
            for bad_payload, param in (
                ({"messages": [{"role": "user", "content": "hi"}], "n": 2}, "n"),
                (
                    {"messages": [{"role": "user", "content": "hi"}], "logprobs": True},
                    "logprobs",
                ),
            ):
                r = client.post(
                    "/v1/chat/completions", headers=self.headers_a, json=bad_payload
                )
                self.assertEqual(r.status_code, 400)
                self.assertEqual(r.json()["error"]["param"], param)

            # Default CORS denies cross-origin preflight (no wildcard '*')
            preflight = client.options(
                "/v1/chat/completions",
                headers={
                    "Origin": "http://localhost:3000",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "Authorization,Content-Type",
                },
            )
            self.assertNotIn("access-control-allow-origin", preflight.headers)

            # Explicit cors_origins allows the configured origin
            tpl_path = server.model_dir() / "target/chat_template.jinja"
            if not tpl_path.is_file():
                tpl_path = self.root / "fake.jinja"
                tpl_path.write_text("{{ messages|tojson }}<|start|>assistant")
            cors_app = server.create_app(
                backend=self.backend,
                tokenizer=FakeTokenizer(),
                chat_template=server.MetaAtemTemplate(tpl_path),
                auth=self.auth,
                model_name="muse-test",
                cors_origins=["http://localhost:3000"],
            )
            with TestClient(cors_app) as cors_client:
                ok_pf = cors_client.options(
                    "/v1/chat/completions",
                    headers={
                        "Origin": "http://localhost:3000",
                        "Access-Control-Request-Method": "POST",
                        "Access-Control-Request-Headers": "Authorization,Content-Type",
                    },
                )
                self.assertEqual(ok_pf.status_code, 200)
                self.assertEqual(
                    ok_pf.headers.get("access-control-allow-origin"),
                    "http://localhost:3000",
                )

            # Non-finite temperature rejected with 400
            inf_req = client.post(
                "/v1/chat/completions",
                headers=self.headers_a,
                content='{"messages":[{"role":"user","content":"hi"}],"temperature":1e309}',
            )
            self.assertEqual(inf_req.status_code, 400)

    def test_anonymous_mode_accepts_dummy_bearer(self) -> None:
        anon_auth = server.ApiKeyAuth(allow_anonymous=True)
        self.assertEqual(anon_auth.authenticate({}), "default")
        self.assertEqual(
            anon_auth.authenticate({"authorization": "Bearer dummy-key"}), "default"
        )
        self.assertEqual(anon_auth.authenticate({"x-api-key": "dummy"}), "default")

        strict_auth = server.ApiKeyAuth({"real-key": "ws1"}, allow_anonymous=True)
        with self.assertRaises(server.HTTPException) as ctx:
            strict_auth.authenticate({"authorization": "Bearer dummy-key"})
        self.assertEqual(ctx.exception.status_code, 401)

    def test_prompt_cache_key_opaque_and_compat_normalizations(self) -> None:
        long_key = "codex:proj/sub.dir:" + ("x" * 150)
        with TestClient(self.app) as client:
            r = client.post(
                "/v1/chat/completions",
                headers=self.headers_a,
                json={
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {
                            "role": "assistant",
                            "content": [{"type": "refusal", "refusal": "nope"}],
                        },
                        {"role": "function", "name": "f", "content": "ok"},
                    ],
                    "prompt_cache_key": long_key,
                    "reasoning_effort": "none",
                    "response_format": {"type": "json_object"},
                },
            )
            self.assertEqual(r.status_code, 200, r.text)
            self.assertIn("openai-processing-ms", r.headers)
            data = r.json()
            self.assertIsNone(data["choices"][0]["logprobs"])
            self.assertIsNone(data["choices"][0]["message"]["refusal"])
            self.assertGreater(
                data["usage"]["completion_tokens_details"]["reasoning_tokens"], 0
            )
            # Plain response (no to=self) reports 0 reasoning tokens via stub plain check
            self.assertIsInstance(data["usage"]["completion_tokens_details"]["reasoning_tokens"], int)
            reqs = self._read_logged_requests()
            self.assertTrue(reqs[-1]["session_id"].startswith("pck_"))
            self.assertLessEqual(len(reqs[-1]["session_id"]), 128)

            # Responses API minimal reasoning, json_object, list tool output, commentary phase
            rr = client.post(
                "/v1/responses",
                headers=self.headers_a,
                json={
                    "input": [
                        {"role": "user", "content": "hi"},
                        {
                            "role": "assistant",
                            "phase": "commentary",
                            "content": "Checking files.",
                        },
                        {
                            "type": "function_call",
                            "call_id": "c1",
                            "name": "read_file",
                            "arguments": "{}",
                        },
                        {
                            "type": "function_call_output",
                            "call_id": "c1",
                            "output": [{"type": "input_text", "text": "file body"}],
                        },
                    ],
                    "reasoning": {"effort": "minimal"},
                    "text": {"format": {"type": "json_object"}},
                    "prompt_cache_key": "opencode:workspace/a:b",
                },
            )
            self.assertEqual(rr.status_code, 200, rr.text)
            self.assertEqual(rr.json()["reasoning"]["effort"], "low")
            self.assertIn("openai-processing-ms", rr.headers)

        # Verify commentary recipient and joined tool output text directly
        msgs = server.responses_input_to_messages(
            [
                {"role": "assistant", "phase": "commentary", "content": "step 1"},
                {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "read_file",
                    "arguments": "{}",
                },
                {
                    "type": "function_call_output",
                    "call_id": "c1",
                    "output": [
                        {"type": "input_text", "text": "hello "},
                        {"type": "output_text", "text": "world"},
                    ],
                },
            ]
        )
        self.assertEqual(msgs[0]["recipient"], "commentary")
        self.assertEqual(msgs[2]["content"], "hello world")

    def test_tool_choice_variants(self) -> None:
        tools = [
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {}},
            },
            {
                "type": "function",
                "name": "other_tool",
                "description": "Other",
                "parameters": {"type": "object", "properties": {}},
            },
        ]
        with TestClient(self.app) as client:
            # required
            r = client.post(
                "/v1/chat/completions",
                headers=self.headers_a,
                json={
                    "messages": [{"role": "user", "content": "TOOL_TEST"}],
                    "tools": tools,
                    "tool_choice": "required",
                },
            )
            self.assertEqual(r.status_code, 200, r.text)

            # Chat Completions specific function
            r_fn = client.post(
                "/v1/chat/completions",
                headers=self.headers_a,
                json={
                    "messages": [{"role": "user", "content": "TOOL_TEST"}],
                    "tools": tools,
                    "tool_choice": {
                        "type": "function",
                        "function": {"name": "get_weather"},
                    },
                },
            )
            self.assertEqual(r_fn.status_code, 200, r_fn.text)

            # Responses specific function
            r_resp = client.post(
                "/v1/responses",
                headers=self.headers_a,
                json={
                    "input": "TOOL_TEST",
                    "tools": tools,
                    "tool_choice": {"type": "function", "name": "get_weather"},
                },
            )
            self.assertEqual(r_resp.status_code, 200, r_resp.text)
            self.assertEqual(len(r_resp.json()["tools"]), 1)
            self.assertEqual(r_resp.json()["tools"][0]["name"], "get_weather")

            # Invalid tool_choice -> 400
            for bad_tc in (
                "invalid",
                {"type": "function", "name": "missing_tool"},
            ):
                bad = client.post(
                    "/v1/responses",
                    headers=self.headers_a,
                    json={"input": "hi", "tools": tools, "tool_choice": bad_tc},
                )
                self.assertEqual(bad.status_code, 400)
                self.assertEqual(bad.json()["error"]["param"], "tool_choice")

            # required without tools -> 400
            no_tools = client.post(
                "/v1/chat/completions",
                headers=self.headers_a,
                json={
                    "messages": [{"role": "user", "content": "hi"}],
                    "tool_choice": "required",
                },
            )
            self.assertEqual(no_tools.status_code, 400)
            self.assertEqual(no_tools.json()["error"]["param"], "tool_choice")

    def test_stop_sequences_stream_and_non_stream(self) -> None:
        with TestClient(self.app) as client:
            r = client.post(
                "/v1/chat/completions",
                headers=self.headers_a,
                json={
                    "messages": [{"role": "user", "content": "hi"}],
                    "stop": " from",
                },
            )
            self.assertEqual(r.status_code, 200, r.text)
            ch = r.json()["choices"][0]
            self.assertEqual(ch["message"]["content"], "Hello")
            self.assertEqual(ch["finish_reason"], "stop")

            # Streaming stop cancels SLOW_CANCEL cleanly
            with client.stream(
                "POST",
                "/v1/chat/completions",
                headers=self.headers_a,
                json={
                    "messages": [{"role": "user", "content": "SLOW_CANCEL"}],
                    "stream": True,
                    "stop": ["word word word"],
                },
            ) as resp:
                self.assertEqual(resp.status_code, 200)
                raw = resp.read().decode("utf-8")
            events = _parse_sse_lines(raw)
            self.assertEqual(events[-1][1], "[DONE]")
            chunks = [json.loads(d) for _, d in events[:-1]]
            text = "".join(
                c["choices"][0]["delta"].get("content", "")
                for c in chunks
                if c.get("choices")
            )
            self.assertEqual(text, "")
            self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")

            # Too many / empty stop sequences -> 400
            for bad_stop in (["a", "b", "c", "d", "e"], [""]):
                br = client.post(
                    "/v1/chat/completions",
                    headers=self.headers_a,
                    json={
                        "messages": [{"role": "user", "content": "hi"}],
                        "stop": bad_stop,
                    },
                )
                self.assertEqual(br.status_code, 400)
                self.assertEqual(br.json()["error"]["param"], "stop")

    def test_responses_input_items_delete_shape_and_cancel(self) -> None:
        with TestClient(self.app) as client:
            r = client.post(
                "/v1/responses",
                headers=self.headers_a,
                json={"input": "hello input items"},
            )
            self.assertEqual(r.status_code, 200, r.text)
            rid = r.json()["id"]

            items = client.get(
                f"/v1/responses/{rid}/input_items", headers=self.headers_a
            )
            self.assertEqual(items.status_code, 200)
            body = items.json()
            self.assertEqual(body["object"], "list")
            self.assertFalse(body["has_more"])
            self.assertEqual(len(body["data"]), 1)
            self.assertEqual(
                body["data"][0]["content"][0]["text"], "hello input items"
            )

            # Workspace isolation
            self.assertEqual(
                client.get(
                    f"/v1/responses/{rid}/input_items", headers=self.headers_b
                ).status_code,
                404,
            )

            # Cannot cancel completed response -> 400
            c_done = client.post(
                f"/v1/responses/{rid}/cancel", headers=self.headers_a
            )
            self.assertEqual(c_done.status_code, 400)
            self.assertEqual(c_done.json()["error"]["code"], "response_not_cancellable")

            # Unknown cancel -> 404
            c_miss = client.post(
                "/v1/responses/resp_does_not_exist/cancel", headers=self.headers_a
            )
            self.assertEqual(c_miss.status_code, 404)

            # Delete returns object="response.deleted"
            d = client.delete(f"/v1/responses/{rid}", headers=self.headers_a)
            self.assertEqual(d.status_code, 200)
            self.assertEqual(
                d.json(), {"id": rid, "object": "response.deleted", "deleted": True}
            )

    @unittest.skipUnless(OPENAI_SDK_AVAILABLE, "openai sdk not installed")
    def test_openai_sdk_contract(self) -> None:
        tools_chat = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "integer"},
                            "detailed": {"type": "boolean"},
                        },
                    },
                },
            }
        ]
        tools_resp = [
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                        "detailed": {"type": "boolean"},
                    },
                },
            }
        ]

        async def _run() -> None:
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver/v1"
            ) as http_client:
                client = openai.AsyncOpenAI(
                    api_key="key-alpha",
                    base_url="http://testserver/v1",
                    http_client=http_client,
                    max_retries=0,
                )
                self.backend.start()
                try:
                    # Models
                    models = await client.models.list()
                    self.assertEqual(models.data[0].id, "muse-test")
                    model = await client.models.retrieve("muse-test")
                    self.assertEqual(model.id, "muse-test")

                    # Chat Completions non-stream
                    cc = await client.chat.completions.create(
                        model="muse-test",
                        messages=[{"role": "user", "content": "hi"}],
                    )
                    self.assertEqual(cc.choices[0].message.content, "Hello from Muse!")

                    # Chat Completions stream with usage + tool_calls
                    async with client.chat.completions.stream(
                        model="muse-test",
                        messages=[{"role": "user", "content": "TOOL_TEST"}],
                        tools=tools_chat,
                        stream_options={"include_usage": True},
                    ) as stream:
                        final_cc = await stream.get_final_completion()
                    tc = final_cc.choices[0].message.tool_calls[0]
                    self.assertEqual(tc.function.name, "get_weather")
                    self.assertEqual(
                        json.loads(tc.function.arguments),
                        {"city": "Hanoi", "days": 3, "detailed": True},
                    )
                    self.assertIsNotNone(final_cc.usage)

                    # Responses create + retrieve + input_items + delete
                    resp = await client.responses.create(
                        model="muse-test",
                        input="hi",
                        tools=tools_resp,
                    )
                    OpenAIResponse.model_validate(resp.model_dump())
                    self.assertEqual(resp.output_text, "Hello from Muse!")
                    got = await client.responses.retrieve(resp.id)
                    self.assertEqual(got.id, resp.id)
                    items = await client.responses.input_items.list(resp.id)
                    self.assertEqual(len(items.data), 1)

                    # Responses stream
                    event_types: list[str] = []
                    async with client.responses.stream(
                        model="muse-test",
                        input="hi",
                    ) as rstream:
                        async for ev in rstream:
                            event_types.append(ev.type)
                        final_r = await rstream.get_final_response()
                    self.assertIn("response.created", event_types)
                    self.assertIn("response.in_progress", event_types)
                    self.assertIn("response.completed", event_types)
                    self.assertEqual(final_r.output_text, "Hello from Muse!")

                    await client.responses.delete(resp.id)

                    # Errors map cleanly to SDK exception classes
                    with self.assertRaises(openai.NotFoundError):
                        await client.models.retrieve("missing-model")
                    with self.assertRaises(openai.BadRequestError):
                        await client.responses.create(
                            model="muse-test",
                            input="hi",
                            tool_choice="invalid",
                        )

                    bad_client = openai.AsyncOpenAI(
                        api_key="wrong-key",
                        base_url="http://testserver/v1",
                        http_client=http_client,
                        max_retries=0,
                    )
                    with self.assertRaises(openai.AuthenticationError):
                        await bad_client.models.list()
                finally:
                    self.backend.stop()

        asyncio.run(_run())

    def test_dashboard_anonymous_mode(self) -> None:
        app = server.create_app(
            backend=self.backend,
            tokenizer=FakeTokenizer(),
            chat_template=self.template,
            auth=server.ApiKeyAuth(allow_anonymous=True),
        )
        with TestClient(app) as client:
            self.assertIn('data-auth="anonymous"', client.get("/dashboard").text)
            self.assertEqual(client.get("/dashboard/api/state").status_code, 200)

    def test_dashboard_html_state_and_sse_stream(self) -> None:
        with TestClient(self.app) as client:
            for route in ("/", "/dashboard"):
                page = client.get(route)
                self.assertEqual(page.status_code, 200)
                self.assertIn("text/html", page.headers["content-type"])
                self.assertIn("Muse MI50", page.text)
                self.assertIn('data-auth="required"', page.text)
                self.assertIn('rel="icon"', page.text)
                self.assertNotIn("key-alpha", page.text)
                self.assertNotIn("https://cdn", page.text)
                self.assertNotIn("http://cdn", page.text)

            # Dashboard API requires authentication when API keys are configured
            self.assertEqual(client.get("/dashboard/api/state").status_code, 401)
            self.assertEqual(client.get("/dashboard/api/stream").status_code, 401)

            initial = client.get("/dashboard/api/state", headers=self.headers_a)
            self.assertEqual(initial.status_code, 200)
            init_data = initial.json()
            for key in (
                "ts",
                "model_name",
                "health",
                "metrics",
                "active_request",
                "recent_requests",
                "gpu",
                "timeseries",
            ):
                self.assertIn(key, init_data)
            self.assertEqual(init_data["recent_requests"], [])

            # Run a real request and confirm sanitized telemetry appears without prompt text
            secret_text = "SECRET_PROMPT_DO_NOT_LEAK_XYZ"
            r = client.post(
                "/v1/chat/completions",
                headers={**self.headers_a, "X-Request-Id": "req_dash_1"},
                json={"messages": [{"role": "user", "content": secret_text}]},
            )
            self.assertEqual(r.status_code, 200)

            after = client.get("/dashboard/api/state", headers=self.headers_a).json()
            self.assertEqual(len(after["recent_requests"]), 1)
            entry = after["recent_requests"][0]
            self.assertEqual(entry["request_id"], "req_dash_1")
            self.assertEqual(entry["endpoint"], "/v1/chat/completions")
            self.assertEqual(entry["status"], "completed")
            self.assertIn("ttft_ms", entry)
            self.assertIn("decode_tok_s", entry)
            self.assertIn("cached_tokens", entry)
            self.assertNotIn(secret_text, json.dumps(after))

            # Cross-workspace isolation on /dashboard/api/state
            after_b = client.get("/dashboard/api/state", headers=self.headers_b).json()
            self.assertEqual(after_b["recent_requests"], [])
            self.assertNotIn("pid", after_b["health"])
            self.assertNotIn("pid", after_b["health"].get("engine", {}))
            _html = (Path(__file__).resolve().parents[1] / "tools" / "dashboard.html").read_text()
            _bce = _html[_html.index("function buildCurlExample"):_html.index("function buildCurlExample") + 1500]
            self.assertNotIn("apiKeyInput", _bce)
            _h = _html[_html.index('$("copyCurlBtn")'):_html.index('$("copyCurlBtn")') + 1200]
            self.assertNotIn("apiKeyInput", _h)
            # Verify /dashboard/api/stream emits a valid snapshot SSE event via ASGI
            async def _read_first_sse(shutdown=False) -> tuple[int, dict[str, str], str]:
                gateway = server._gateway_server(self.app, "127.0.0.1", 0) if shutdown else None
                status_code = 0
                headers: dict[str, str] = {}
                chunks: list[bytes] = []
                got_chunk = asyncio.Event()

                async def receive() -> dict[str, Any]:
                    if gateway:
                        await asyncio.Future()  # The browser keeps its SSE connection open.
                    await got_chunk.wait()
                    return {"type": "http.disconnect"}

                async def send(message: dict[str, Any]) -> None:
                    nonlocal status_code, headers
                    if message["type"] == "http.response.start":
                        status_code = message["status"]
                        headers = {
                            k.decode("latin-1").lower(): v.decode("latin-1")
                            for k, v in message.get("headers", [])
                        }
                    elif message["type"] == "http.response.body":
                        body = message.get("body", b"")
                        if body:
                            if gateway and not chunks:
                                gateway.handle_exit(signal.SIGINT, None)
                            chunks.append(body)
                            got_chunk.set()

                scope = {
                    "type": "http",
                    "asgi": {"version": "3.0"},
                    "http_version": "1.1",
                    "method": "GET",
                    "scheme": "http",
                    "path": "/dashboard/api/stream",
                    "raw_path": b"/dashboard/api/stream",
                    "query_string": b"",
                    "headers": [(b"authorization", b"Bearer key-alpha")],
                    "client": ("127.0.0.1", 12345),
                    "server": ("127.0.0.1", 8000),
                }
                await asyncio.wait_for(self.app(scope, receive, send), timeout=3.0)
                return status_code, headers, b"".join(chunks).decode("utf-8")

            st, hdrs, raw_sse = asyncio.run(_read_first_sse())
            self.assertEqual(st, 200)
            self.assertIn("text/event-stream", hdrs["content-type"])
            events = _parse_sse_lines(raw_sse)
            self.assertGreaterEqual(len(events), 1)
            self.assertEqual(events[0][0], "snapshot")
            snap = json.loads(events[0][1])
            self.assertEqual(len(snap["recent_requests"]), 1)
            self.assertEqual(snap["timeseries"], [])
            self.assertNotIn("requests_total", snap["metrics"])

            # Ctrl+C must end the response even without an http.disconnect.
            st, _, stream = asyncio.run(_read_first_sse(shutdown=True))
            self.assertEqual(st, 200)
            self.assertEqual(len(_parse_sse_lines(stream)), 1)

    def test_subtask_1b3_preauth_health_model_keepalive_and_fairness(self) -> None:
        with TestClient(self.app) as client:
            # Pre-auth blocks unauthenticated /metrics and malformed JSON before body parsing
            self.assertEqual(client.get("/metrics").status_code, 401)
            bad_json_unauth = client.post(
                "/v1/chat/completions",
                content=b"{not-valid-json",
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(bad_json_unauth.status_code, 401)

            # Unauthenticated /health returns minimal liveness without engine or pid
            anon_health = client.get("/health")
            self.assertEqual(anon_health.status_code, 200)
            self.assertEqual(set(anon_health.json().keys()), {"status"})

            # Unknown body.model returns 404 model_not_found
            bad_chat = client.post(
                "/v1/chat/completions",
                headers=self.headers_a,
                json={"model": "no-such-model", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(bad_chat.status_code, 404)
            self.assertEqual(bad_chat.json()["error"]["code"], "model_not_found")
            bad_resp = client.post(
                "/v1/responses",
                headers=self.headers_a,
                json={"model": "no-such-model", "input": "hi"},
            )
            self.assertEqual(bad_resp.status_code, 404)
            self.assertEqual(bad_resp.json()["error"]["code"], "model_not_found")

            # Dashboard CSP includes frame-ancestors 'none' and 429 retry exists in HTML
            dash_page = client.get("/dashboard")
            self.assertIn("frame-ancestors 'none'", dash_page.headers.get("content-security-policy", ""))
            self.assertIn("state.sseRetryMs", dash_page.text)

            # Dashboard workspace filter runs before [:50] slice
            self.backend.recent_requests.appendleft(
                {"request_id": "old_alpha", "workspace_id": "ws_alpha", "status": "completed"}
            )
            for i in range(60):
                self.backend.recent_requests.appendleft(
                    {"request_id": f"beta_{i}", "workspace_id": "ws_beta", "status": "completed"}
                )
            alpha_state = client.get("/dashboard/api/state", headers=self.headers_a).json()
            self.assertTrue(any(r["request_id"] == "old_alpha" for r in alpha_state["recent_requests"]))

            # SSE keepalive emitted while waiting for delayed generation
            orig_keepalive = server.SSE_KEEPALIVE_S
            try:
                server.SSE_KEEPALIVE_S = 0.008
                stream_resp = client.post(
                    "/v1/chat/completions",
                    headers=self.headers_a,
                    json={"messages": [{"role": "user", "content": "SLOW_CANCEL"}], "max_tokens": 4, "stream": True},
                )
                self.assertEqual(stream_resp.status_code, 200)
                self.assertIn(": keepalive\n\n", stream_resp.text)
            finally:
                server.SSE_KEEPALIVE_S = orig_keepalive

        # ResponseStore byte-fairness evicts heavy-byte workspace before light-byte workspace
        store = server.ResponseStore(max_entries=100, max_bytes=700)
        store.put(server.StoredResponse("r_light_1", "ws_light", "s1", [{"role": "user", "content": "a"}], {"id": "r_light_1"}, 1.0))
        store.put(server.StoredResponse("r_light_2", "ws_light", "s2", [{"role": "user", "content": "b"}], {"id": "r_light_2"}, 2.0))
        store.put(server.StoredResponse("r_heavy_1", "ws_heavy", "s3", [{"role": "user", "content": "x" * 400}], {"id": "r_heavy_1"}, 3.0))
        store.put(server.StoredResponse("r_light_3", "ws_light", "s4", [{"role": "user", "content": "c"}], {"id": "r_light_3"}, 4.0))
        self.assertIsNotNone(store.get("r_light_1", "ws_light"))
        self.assertIsNone(store.get("r_heavy_1", "ws_heavy"))

        # PromptTokenCache byte budget + per-workspace fairness
        eot = "<" + "|eot|>"
        cache = server.PromptTokenCache(max_entries=10, max_total_bytes=400)
        tok = FakeTokenizer()
        cache.encode(tok, "ws_a", "s1", "hello" + eot + "a")
        cache.encode(tok, "ws_b", "s1", "x" * 35 + eot + "b")
        cache.encode(tok, "ws_a", "s2", "world" + eot + "c")
        self.assertLessEqual(cache._total_bytes, 400)
        self.assertIn("ws_a", cache._by_ws)
        self.assertNotIn("ws_b", cache._by_ws)


@unittest.skipUnless(
    SERVER_DEPS_AVAILABLE, "server deps (fastapi, httpx, jinja2) not installed"
)
class MuseServeSubprocessTests(unittest.TestCase):
    """Focused real-subprocess tests for pipe I/O, SIGUSR1 cancel, and crash recovery."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.root = Path(self.tmpdir.name)
        self.fake_bin = self.root / "fake_muse_run.py"
        self.fake_bin.write_text(
            f"#!{sys.executable}\n{FAKE_MUSE_RUN_SCRIPT}", encoding="utf-8"
        )
        self.fake_bin.chmod(0o755)
        self.model_marker = self.root / "model.mi50"
        self.model_marker.write_bytes(b"mock")
        self.tok = FakeTokenizer()

    def test_queued_http_cancel_returns_terminal_response(self):
        backend = server.MuseServeBackend(server.EngineConfig(
            binary=self.fake_bin, model=self.model_marker))
        template = self.root / "chat.jinja"
        template.write_text("{{ messages|tojson }}<|start|>assistant")
        app = server.create_app(backend=backend, tokenizer=self.tok,
                                chat_template=server.MetaAtemTemplate(template),
                                auth=server.ApiKeyAuth({"key": "ws"}), lazy_start=True)

        async def run():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                    base_url="http://test", headers={"Authorization": "Bearer key"}) as client:
                async def post(rid, stream):
                    return await client.post("/v1/responses", headers={"X-Request-ID": rid},
                                             json={"input": "SLOW_CANCEL", "stream": stream})

                active = asyncio.create_task(post("active", False))
                try:
                    while not backend.has_active_request():
                        await asyncio.sleep(.01)
                    for stream in (False, True):
                        waiter = asyncio.create_task(post("waiting", stream))
                        while not backend.metrics_dict(0)["queued_requests"]:
                            await asyncio.sleep(.01)
                        cancel = await client.post("/v1/requests/waiting/cancel")
                        self.assertEqual(cancel.status_code, 200)
                        response = await asyncio.wait_for(waiter, 2)
                        self.assertEqual(response.status_code, 200)
                        if stream:
                            self.assertIn('"status":"cancelled"', response.text.replace(" ", ""))
                        else:
                            self.assertEqual(response.json()["status"], "cancelled")
                        self.assertFalse(active.done())
                finally:
                    backend.cancel_request("active", "ws")
                    await active
                    backend.stop()

        asyncio.run(asyncio.wait_for(run(), 10))

    def test_cancel_queued_same_id_other_workspace(self):
        backend = server.MuseServeBackend(server.EngineConfig(
            binary=self.fake_bin, model=self.model_marker))

        async def run():
            async def consume(ws):
                return [v async for kind, v in backend.stream_generate(
                    ids=self.tok.encode("SLOW_CANCEL").ids, max_tokens=100, temp=1,
                    top_k=64, top_p=.95, seed=906, request_id="same", session_id="s",
                    workspace_id=ws) if kind == "final"]

            first = asyncio.create_task(consume("alpha"))
            try:
                while not backend.has_active_request():
                    await asyncio.sleep(.01)
                second = asyncio.create_task(consume("beta"))
                deadline = time.monotonic() + 2.0
                while backend.metrics_dict(0)["queued_requests"] < 1 and time.monotonic() < deadline:
                    await asyncio.sleep(0.01)
                self.assertTrue(backend.cancel_request("same", "beta"))
                result, = await asyncio.wait_for(second, 1)
                self.assertTrue(result.cancelled)
                self.assertEqual(result.out_ids, [])
                self.assertFalse(first.done())
                tok_deadline = time.monotonic() + 2.0
                while (backend.active_request_snapshot() or {}).get("generated_tokens", 0) < 1 and time.monotonic() < tok_deadline:
                    await asyncio.sleep(0.01)
                self.assertTrue(backend.cancel_request("same", "alpha"))
                self.assertTrue((await first)[0].cancelled)
                self.assertEqual(backend.metrics_dict(0)["queued_requests"], 0)
            finally:
                backend.cancel_request("same", "alpha")
                backend.stop()

        asyncio.run(asyncio.wait_for(run(), 5))

    def test_sampled_stop_commits_only_acknowledged_prefix(self) -> None:
        backend = server.MuseServeBackend(server.EngineConfig(
            binary=self.fake_bin, model=self.model_marker, assistant=self.model_marker,
            spec_draft_sampling="probabilistic",
        ))

        async def run():
            try:
                for turn in range(2):
                    tokens = []
                    async for kind, val in backend.stream_generate(
                        ids=[42], max_tokens=16, temp=1, top_k=64, top_p=.95, seed=906,
                        request_id=f"stop_{turn}", session_id="s", workspace_id="ws",
                        text_stops=True,
                    ):
                        if kind == "token":
                            tokens.append(val)
                            if len(tokens) == 3:
                                self.assertTrue(backend.stop_request(f"stop_{turn}", "ws"))
                        else:
                            self.assertEqual(len(tokens), 3)
                            self.assertEqual(val.out_ids, tokens)
                            self.assertFalse(val.cancelled)
            finally:
                backend.stop()

        asyncio.run(asyncio.wait_for(run(), timeout=10))

    def test_live_layer_trace_and_structured_logging(self) -> None:
        from tools.inference_log import JsonFormatter

        flag = self.root / "trace.enabled"
        backend = server.MuseServeBackend(server.EngineConfig(
            binary=self.fake_bin, model=self.model_marker, trace_flag=flag,
        ))

        async def run() -> None:
            try:
                for i in range(3):
                    if i == 1:
                        flag.touch()
                    if i == 2:
                        flag.unlink()
                    async for _ in backend.stream_generate(
                        ids=self.tok.encode("PRIVATE_SENTINEL").ids, max_tokens=32,
                        temp=0, top_k=0, top_p=1, seed=906, request_id=f"turn_{i}",
                        session_id="sess", workspace_id="ws",
                    ):
                        pass
            finally:
                backend.stop()

        with self.assertLogs("muse.inference", level="INFO") as logs:
            asyncio.run(run())
        lines = [JsonFormatter().format(r) for r in logs.records]
        self.assertNotIn("PRIVATE_SENTINEL", "".join(lines))
        self.assertNotIn("out_ids", "".join(lines))
        events = [json.loads(line) for line in lines]
        starts = [e for e in events if e["event"] == "request_start"]
        self.assertEqual([e["trace"] for e in starts], [False, True, False])
        self.assertEqual(len({e["pid"] for e in starts}), 1)
        layers = [e for e in events if e["event"] == "layers"]
        self.assertEqual([e["request_id"] for e in layers], ["turn_1"])
        self.assertEqual(layers[0]["layers"][0]["gpu_us"], 12.5)
        ends = [e for e in events if e["event"] == "request_end"]
        self.assertEqual(len(ends), 3)
        self.assertIn("ttft_ms", ends[0])

    def test_subprocess_argv_forwarding_and_streaming(self) -> None:
        assistant_path = self.root / "assistant.mi50"
        assistant_path.write_bytes(b"mock")
        cfg = server.EngineConfig(
            binary=self.fake_bin,
            model=self.model_marker,
            assistant=assistant_path,
            adapters_dir=self.root / "adapters",
            adapter="meepen",
            draft_block="adaptive",
            kv_cache_ram_mib=16384,
            kv_cache_max_sessions=32,
            cancel_timeout_s=5.0,
        )
        backend = server.MuseServeBackend(cfg)

        async def _run() -> list[int]:
            backend.start()
            try:
                out_ids: list[int] = []
                async for kind, val in backend.stream_generate(
                    ids=self.tok.encode("say hello").ids,
                    max_tokens=64,
                    temp=0.0,
                    top_k=0,
                    top_p=1.0,
                    seed=7,
                    request_id="req_sub_1",
                    session_id="sess_sub_1",
                    workspace_id="ws_alpha",
                ):
                    if kind == "final":
                        out_ids = val.out_ids
                return out_ids
            finally:
                backend.stop()

        out_ids = asyncio.run(_run())
        self.assertIn("Hello from Muse!", self.tok.decode(out_ids))
        argv = json.loads(
            Path(f"{self.model_marker}.argv.json").read_text(encoding="utf-8")
        )
        self.assertIn("--serve", argv)
        self.assertEqual(argv[argv.index("--kv-cache-ram-mib") + 1], "16384")
        self.assertEqual(argv[argv.index("--kv-cache-max-sessions") + 1], "32")
        self.assertEqual(argv[argv.index("--chunk") + 1], "512")
        self.assertEqual(argv[argv.index("--adapters-dir") + 1], str(self.root / "adapters"))
        self.assertEqual(argv[argv.index("--adapter") + 1], "meepen")
        self.assertEqual(argv[argv.index("--assistant") + 1], str(assistant_path))
        self.assertEqual(argv[argv.index("--draft-block") + 1], "adaptive")

    def test_subprocess_error_sigusr1_cancel_and_serial_order(self) -> None:
        cfg = server.EngineConfig(
            binary=self.fake_bin,
            model=self.model_marker,
            kv_cache_ram_mib=1024,
            kv_cache_max_sessions=8,
            cancel_timeout_s=5.0,
        )
        backend = server.MuseServeBackend(cfg)

        async def _run() -> tuple[list[int], bool, list[int], list[str]]:
            backend.start()
            try:
                # 1. Error JSONL line surfaces as BackendError and process recovers.
                with self.assertRaisesRegex(server.BackendError, "simulated failure"):
                    async for _kind, _val in backend.stream_generate(
                        ids=self.tok.encode("TRIGGER_ERROR").ids,
                        max_tokens=32,
                        temp=0.0,
                        top_k=0,
                        top_p=1.0,
                        seed=1,
                        request_id="req_err_1",
                        session_id="sess_e",
                        workspace_id="ws_alpha",
                    ):
                        pass

                # 2. SIGUSR1 cancels active generation mid-stream.
                seen: list[int] = []
                cancelled = False

                async def _trigger_cancel() -> None:
                    for _ in range(50):
                        if seen and backend.has_active_request():
                            backend.cancel_request("req_slow_1", workspace_id="ws_alpha")
                            return
                        await asyncio.sleep(0.01)

                cancel_task = asyncio.create_task(_trigger_cancel())
                async for kind, val in backend.stream_generate(
                    ids=self.tok.encode("SLOW_CANCEL").ids,
                    max_tokens=200,
                    temp=0.0,
                    top_k=0,
                    top_p=1.0,
                    seed=1,
                    request_id="req_slow_1",
                    session_id="sess_c",
                    workspace_id="ws_alpha",
                ):
                    if kind == "token":
                        seen.append(val)
                    elif kind == "final":
                        cancelled = val.cancelled
                await cancel_task

                # 3. Serial execution without overlap preserves per-request tokenizer_ms.
                results: list[str] = []

                async def one(rid: str, tok_ms: float) -> None:
                    async for kind, val in backend.stream_generate(
                        ids=self.tok.encode("next").ids,
                        max_tokens=64,
                        temp=0.0,
                        top_k=0,
                        top_p=1.0,
                        seed=1,
                        request_id=rid,
                        session_id="sess_s",
                        workspace_id="ws_alpha",
                        tokenizer_ms=tok_ms,
                    ):
                        if kind == "final":
                            results.append(val.request_id)

                await asyncio.gather(one("req_ser_1", 1.25), one("req_ser_2", 8.5))
                return seen, cancelled, [len(results)], results
            finally:
                backend.stop()

        seen, cancelled, _, results = asyncio.run(_run())
        self.assertTrue(cancelled)
        self.assertLess(len(seen), 500)
        self.assertEqual(set(results), {"req_ser_1", "req_ser_2"})
        timings = {r["request_id"]: r["tokenizer_ms"] for r in backend.recent_requests}
        self.assertEqual(timings["req_ser_1"], 1.25)
        self.assertEqual(timings["req_ser_2"], 8.5)
        self.assertEqual(backend.tokenizer_ms, timings[results[-1]])

    def test_subprocess_crash_restart_recovery(self) -> None:
        cfg = server.EngineConfig(
            binary=self.fake_bin,
            model=self.model_marker,
            kv_cache_ram_mib=1024,
            kv_cache_max_sessions=8,
            cancel_timeout_s=5.0,
        )
        backend = server.MuseServeBackend(cfg)
        official = self.root / "fake.jinja"
        official.write_text("{{ messages|tojson }}<|start|>assistant")
        app = server.create_app(
            backend=backend,
            tokenizer=self.tok,
            chat_template=server.MetaAtemTemplate(official),
            auth=server.ApiKeyAuth({"key-alpha": "ws_alpha"}),
            model_name="muse-sub",
        )
        headers = {"Authorization": "Bearer key-alpha"}
        with TestClient(app) as client:
            crash = client.post(
                "/v1/chat/completions",
                headers=headers,
                json={"messages": [{"role": "user", "content": "TRIGGER_CRASH"}]},
            )
            self.assertEqual(crash.status_code, 502)

            recovered = client.post(
                "/v1/chat/completions",
                headers=headers,
                json={"messages": [{"role": "user", "content": "hello after crash"}]},
            )
            self.assertEqual(recovered.status_code, 200)
            self.assertEqual(
                recovered.json()["choices"][0]["message"]["content"],
                "Hello from Muse!",
            )
            self.assertEqual(backend.metrics.subprocess_restarts_total, 1)

    def test_atem_header_and_replacement_char_bounds(self) -> None:
        parser = server.AtemStreamParser({})
        out = parser.feed("to=10\nhello world") + parser.finish()
        self.assertEqual(out, [("text", "to=10\nhello world")])

        class AlwaysReplTok:
            def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
                del ids, skip_special_tokens
                return "\ufffd"

        dec = server.TokenStreamDecoder(AlwaysReplTok())
        emitted = [dec.push(1) for _ in range(10)]
        self.assertEqual(emitted[7], "\ufffd")
        self.assertEqual(dec.flush(), "\ufffd")


    def test_prompt_token_cache_incremental_and_isolated(self) -> None:
        class CountingTokenizer:
            def __init__(self, inner: FakeTokenizer) -> None:
                self._inner = inner
                self.chars = 0
                self.calls = 0
            def encode(self, text: str, add_special_tokens: bool = False):
                self.chars += len(text); self.calls += 1
                return self._inner.encode(text, add_special_tokens=add_special_tokens)
        base = FakeTokenizer(); tok = CountingTokenizer(base)
        cache = server.PromptTokenCache(max_entries=2)
        t1 = "<|start|>" + "A" * 200 + "<|eot|>"
        t2 = t1 + "<|start|>" + "B" * 20 + "<|eot|>" + "new suffix"
        self.assertEqual(cache.encode(tok, "ws1", "s1", t1), list(base.encode(t1, add_special_tokens=False).ids))
        first_chars = tok.chars; tok.chars = 0
        out2 = cache.encode(tok, "ws1", "s1", t2)
        self.assertEqual(out2, list(base.encode(t2, add_special_tokens=False).ids))
        self.assertLess(tok.chars, len(t2) // 4)
        self.assertLess(tok.chars, first_chars)
        tok.chars = 0
        self.assertEqual(cache.encode(tok, "ws2", "s1", t1), list(base.encode(t1, add_special_tokens=False).ids))
        self.assertEqual(tok.chars, len(t1))
        diverged = "<|start|>" + "C" * 50 + "<|eot|>"
        self.assertEqual(cache.encode(tok, "ws1", "s1", diverged), list(base.encode(diverged, add_special_tokens=False).ids))
        for i in range(3):
            cache.encode(tok, f"ws{i}", "s", "<|eot|>")
        self.assertLessEqual(len(cache._entries), 2)

if __name__ == "__main__":
    unittest.main()
