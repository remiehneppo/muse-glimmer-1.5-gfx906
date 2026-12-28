"""Tests for tools/server.py OpenAI gateway, ATEM template, streaming, auth, and SIGUSR1 cancel."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from typing import Any, ClassVar

try:
    from fastapi.testclient import TestClient

    from tools import server

    SERVER_DEPS_AVAILABLE = True
except ImportError:
    SERVER_DEPS_AVAILABLE = False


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
        if log_path:
            with open(log_path + ".requests.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(req) + "\\n")

        prompt = dec(req["ids"])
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
                sys.stdout.write(json.dumps({"token": tok, "request_id": rid}) + "\\n")
                sys.stdout.flush()
            out_ids.append(tok)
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
        official = (
            Path(__file__).resolve().parents[1]
            / ".local"
            / "target"
            / "chat_template.jinja"
        )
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
        target = root / ".local/target"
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


@unittest.skipUnless(
    SERVER_DEPS_AVAILABLE, "server deps (fastapi, httpx, jinja2) not installed"
)
class ServerIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.root = Path(self.tmpdir.name)
        self.fake_bin = self.root / "fake_muse_run.py"
        self.fake_bin.write_text(FAKE_MUSE_RUN_SCRIPT, encoding="utf-8")
        self.fake_bin.chmod(0o755)
        self.model_marker = self.root / "model.mi50"
        self.model_marker.write_bytes(b"mock")

        official = (
            Path(__file__).resolve().parents[1]
            / ".local"
            / "target"
            / "chat_template.jinja"
        )
        self.cfg = server.EngineConfig(
            binary=Path(sys.executable),
            model=self.model_marker,
            kv_cache_ram_mib=16384,
            kv_cache_max_sessions=32,
            cancel_timeout_s=5.0,
        )
        # Wrap sys.executable so Popen runs our fake muse-run script cleanly.
        orig_build = self.cfg.build_command

        def _build_with_script() -> list[str]:
            cmd = orig_build()
            return [cmd[0], str(self.fake_bin), *cmd[1:]]

        self.cfg.build_command = _build_with_script  # type: ignore[method-assign]
        self.backend = server.MuseServeBackend(self.cfg)
        self.auth = server.ApiKeyAuth({"key-alpha": "ws_alpha", "key-beta": "ws_beta"})
        if not official.is_file():
            official = self.root / "fake.jinja"
            official.write_text("{{ messages|tojson }}<|start|>assistant")
        self.app = server.create_app(
            backend=self.backend,
            tokenizer=FakeTokenizer(),
            chat_template=server.MetaAtemTemplate(official),
            auth=self.auth,
            response_store=server.ResponseStore(max_entries=16),
            model_name="muse-test",
        )
        self.headers_a = {"Authorization": "Bearer key-alpha"}
        self.headers_b = {"x-api-key": "key-beta"}

    def _read_logged_requests(self) -> list[dict[str, Any]]:
        path = Path(f"{self.model_marker}.requests.jsonl")
        if not path.is_file():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line
        ]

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

            # Verify CLI cache flags and JSONL request payload.
            argv = json.loads(
                Path(f"{self.model_marker}.argv.json").read_text(encoding="utf-8")
            )
            self.assertIn("--kv-cache-ram-mib", argv)
            self.assertIn("16384", argv)
            self.assertIn("--kv-cache-max-sessions", argv)
            self.assertIn("32", argv)
            self.assertIn("--serve", argv)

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

            # Verify health and metrics reflect cache stats from final bench JSON.
            health = client.get("/health").json()
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["engine"]["kv_cache_ram_mib"], 16384)
            self.assertEqual(health["engine"]["kv_cache_max_sessions"], 32)
            metrics_json = client.get("/metrics?format=json").json()
            self.assertEqual(metrics_json["cache_bytes"], 4096)
            self.assertEqual(metrics_json["evictions"], 1)
            self.assertEqual(metrics_json["save_ms"], 1.25)
            self.assertEqual(metrics_json["restore_ms"], 0.75)
            prom = client.get("/metrics").text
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

    def test_assistant_flags_streaming_and_tool_calls(self) -> None:
        assistant_path = self.root / "fake-assistant.mi50"
        assistant_path.write_bytes(b"placeholder")
        df_marker = self.root / "df-model.mi50"
        df_marker.write_bytes(b"placeholder")
        df_cfg = server.EngineConfig(
            binary=Path(sys.executable),
            model=df_marker,
            assistant=assistant_path,
            draft_block="adaptive",
            kv_cache_ram_mib=1024,
            kv_cache_max_sessions=8,
            cancel_timeout_s=5.0,
        )
        orig_build = df_cfg.build_command

        def _build_df() -> list[str]:
            cmd = orig_build()
            return [cmd[0], str(self.fake_bin), *cmd[1:]]

        df_cfg.build_command = _build_df  # type: ignore[method-assign]
        df_backend = server.MuseServeBackend(df_cfg)
        official = Path(".local/target/chat_template.jinja")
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

        argv = json.loads(Path(f"{df_marker}.argv.json").read_text(encoding="utf-8"))
        self.assertIn("--assistant", argv)
        self.assertIn(str(assistant_path), argv)
        self.assertIn("--draft-block", argv)
        self.assertIn("adaptive", argv)

    def test_vram_cache_flag_forwarded(self) -> None:
        cfg = server.EngineConfig(kv_cache_vram_mib=4096)
        cmd = cfg.build_command()
        self.assertIn("--kv-cache-vram-mib", cmd)
        self.assertEqual(cmd[cmd.index("--kv-cache-vram-mib") + 1], "4096")
        args = server.make_arg_parser().parse_args(["--kv-cache-vram-mib", "8192"])
        self.assertEqual(args.kv_cache_vram_mib, 8192)


if __name__ == "__main__":
    unittest.main()
