"""Exercise the multiplexed subprocess boundary without the HIP runtime."""

import asyncio
import tempfile
import threading
import unittest
from pathlib import Path

from tools.atem import BackendError
from tools.serve_backend import EngineConfig, MuseServeBackend

FAKE_NATIVE = """#!/usr/bin/env python3
import json
import sys

active = {}
for line in sys.stdin:
    obj = json.loads(line)
    h = obj["handle"]
    def reply(**fields):
        print(json.dumps(dict(handle=h, **fields)), flush=True)
    if obj["op"] == "submit":
        assert obj["token_ack"]
        assert len(active) < 3
        if "rgb_frames" in obj:
            assert not active
        if obj["request_id"] == "crash":
            sys.exit(8)
        if obj["request_id"] == "bad":
            reply(error="bad request")
            continue
        active[h] = [obj["ids"][0]]
        reply(accepted=True, slot=len(active)-1, effective_l1_bytes=256,
              active_kv_bytes=1024 * len(active))
        reply(token=active[h][0], ack=True, dflash_active=True)
    elif obj["op"] == "cancel":
        active.pop(h)
        reply(error="cancelled")
        reply(token=999, ack=True)  # late event must be dropped
    else:
        assert obj["op"] == "ack"
        seq = active[h]
        if obj["ack"] == "stop" or len(seq) == 3:
            reply(out_ids=active.pop(h), dflash=True, dflash_cycles=2)
        else:
            seq.append(seq[-1] + 1)
            reply(token=seq[-1], ack=True, dflash_active=True)
"""


class MultiServeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        binary = Path(tmp.name) / "mock-native"
        binary.write_text(FAKE_NATIVE)
        binary.chmod(0o700)
        self.backend = MuseServeBackend(
            EngineConfig(binary=binary, batch_slots=3, kv_cache_vram_mib=10240)
        )
        self.addCleanup(self.backend.stop)

    def stream(self, request, seed=1, workspace="ws", session=None, rgb=b""):
        return self.backend.stream_generate(
            ids=[seed],
            max_tokens=8,
            temp=0,
            top_k=1,
            top_p=1,
            seed=0,
            request_id=request,
            workspace_id=workspace,
            session_id=session or request,
            rgb=rgb,
        )

    async def drain(self, stream):
        async def collect():
            return [value async for _, value in stream]

        values = await asyncio.wait_for(collect(), 4)
        return values[:-1], values[-1]

    async def wait_queued(self, count):
        async def ready():
            while self.backend.metrics_dict(0)["queued_requests"] != count:
                await asyncio.sleep(0.01)

        await asyncio.wait_for(ready(), 2)

    async def test_dashboard_telemetry_snapshot_no_workspace_three_streams(self):
        from tools.dashboard import DashboardTelemetry

        streams = [
            self.stream("a", 10, "alpha"),
            self.stream("b", 20, "beta"),
            self.stream("c", 30, "gamma"),
        ]
        for stream in streams:
            self.addAsyncCleanup(stream.aclose)
        await asyncio.wait_for(asyncio.gather(*(anext(s) for s in streams)), 4)
        await asyncio.wait_for(asyncio.gather(*(anext(s) for s in streams)), 4)
        queued = self.stream("pending", 40, "beta")
        self.addAsyncCleanup(queued.aclose)
        pending = asyncio.create_task(anext(queued))
        await self.wait_queued(1)
        telemetry = DashboardTelemetry(sample_interval_s=0)
        snapshot = telemetry.snapshot(self.backend, 0, "muse")
        active = snapshot["active_slots"]
        self.assertEqual(len(active), 3)
        self.assertEqual(snapshot["active_request"], active[0])
        self.assertEqual({s["request_id"] for s in active}, {"a", "b", "c"})
        point = snapshot["timeseries"][-1]
        rates = [s["live_tok_s"] for s in sorted(active, key=lambda s: s["slot"])]
        self.assertEqual(point["slot_tok_s"], rates)
        self.assertGreater(sum(rates), 0)
        self.assertAlmostEqual(point["total_decode_tok_s"], sum(rates))
        self.assertEqual(snapshot["waiting_requests"][0]["request_id"], "pending")
        scoped = telemetry.snapshot(self.backend, 0, "muse", workspace_id="alpha")
        self.assertEqual(scoped["waiting_requests"], [])
        self.assertEqual(scoped["active_request"]["request_id"], "a")
        self.assertEqual(scoped["metrics"]["active_requests"], 1)
        self.assertTrue(self.backend.cancel_request("pending", "beta"))
        self.assertEqual((await pending)[0], "final")
        await asyncio.gather(*(self.drain(s) for s in streams))

    async def test_three_streams_independent_ack_cancel_stop(self):
        a = self.stream("same", 10, "alpha")
        b = self.stream("same", 20, "beta")
        c = self.stream("other", 30)
        heads = await asyncio.wait_for(asyncio.gather(anext(a), anext(b), anext(c)), 4)
        self.assertEqual(heads, [("token", 10), ("token", 20), ("token", 30)])
        self.assertEqual(self.backend.health(0)["engine"]["active_slots"], 3)
        self.assertIn("muse_dflash_active_slots 3", self.backend.metrics_prometheus(0))
        self.assertFalse(self.backend.cancel_request("same"))
        self.assertFalse(self.backend.cancel_request("same", "wrong"))
        self.assertTrue(self.backend.cancel_request("same", "beta"))
        self.assertTrue(self.backend.stop_request("other", "ws"))
        self.assertTrue((await self.drain(b))[1].cancelled)
        self.assertFalse((await self.drain(c))[1].cancelled)
        self.assertEqual(
            (await self.drain(self.stream("same", 40, "beta")))[0], [40, 41, 42]
        )
        self.assertEqual((await self.drain(a))[0], [11, 12])
        self.assertEqual(self.backend.active_count(), 0)
        self.assertEqual(self.backend.metrics.requests_cancelled, 1)
        self.assertEqual(self.backend.metrics.requests_succeeded, 3)

    async def test_queue_limit_and_round_robin(self):
        holders = [self.stream(f"hold_{i}") for i in range(3)]
        await asyncio.gather(*(anext(h) for h in holders))
        turns = [
            self.stream(f"q_{i}", workspace="alpha" if i < 31 else "beta")
            for i in range(32)
        ]
        waiting = [asyncio.create_task(anext(t)) for t in turns]
        await self.wait_queued(32)
        with self.assertRaisesRegex(BackendError, "queue is full"):
            await anext(self.stream("overflow"))
        await self.drain(holders[0])
        await asyncio.wait_for(waiting[0], 2)
        await self.drain(turns[0])
        await asyncio.wait_for(waiting[31], 2)
        self.assertFalse(waiting[1].done())
        for i in range(1, 31):
            self.assertTrue(self.backend.cancel_request(f"q_{i}", "alpha"))
        for kind, result in await asyncio.gather(*waiting[1:31]):
            self.assertEqual(kind, "final")
            self.assertTrue(result.cancelled)
        await asyncio.gather(*(self.drain(t) for t in [*holders[1:], turns[31]]))

    async def test_session_queue_cancel_and_duplicate(self):
        a = self.stream("first", session="sess")
        await anext(a)
        with self.assertRaises(BackendError):
            await anext(self.stream("first"))
        second = asyncio.create_task(self.drain(self.stream("second", session="sess")))
        third = asyncio.create_task(self.drain(self.stream("third", session="sess")))
        await self.wait_queued(2)
        self.assertEqual(self.backend.health(0)["engine"]["queued_requests"], 2)
        self.assertTrue(self.backend.cancel_request("second", "ws"))
        self.assertTrue((await second)[1].cancelled)
        self.assertFalse(third.done())
        await a.aclose()
        self.assertEqual((await third)[0], [1, 2, 3])

    async def test_busy_session_does_not_block_other_sessions_in_workspace(self):
        first = self.stream("first", session="shared")
        await anext(first)
        second = self.stream("second", session="shared")
        waiting = asyncio.create_task(anext(second))
        await self.wait_queued(1)
        third = self.stream("third", session="shared")
        later = asyncio.create_task(anext(third))
        await self.wait_queued(2)
        try:
            independent = self.stream("independent", 40)
            self.assertEqual((await self.drain(independent))[0], [40, 41, 42])
            self.assertFalse(waiting.done())
            self.assertFalse(later.done())
        finally:
            await first.aclose()
        await asyncio.wait_for(waiting, 2)
        self.assertFalse(later.done())
        await self.drain(second)
        await asyncio.wait_for(later, 2)
        await self.drain(third)

    async def test_exclusive_vision_and_return_to_text(self):
        a = self.stream("first")
        await anext(a)
        vision = asyncio.create_task(self.drain(self.stream("vision", rgb=b"abcd")))
        await self.wait_queued(1)
        self.assertEqual(self.backend.metrics_dict(0)["queued_requests"], 1)
        await self.drain(a)
        self.assertEqual((await vision)[0], [1, 2, 3])
        self.assertEqual((await self.drain(self.stream("text")))[0], [1, 2, 3])

    async def test_failure_scope_and_restart(self):
        a = self.stream("first")
        await anext(a)
        with self.assertRaisesRegex(BackendError, "bad request"):
            await self.drain(self.stream("bad"))
        self.assertTrue(self.backend.is_alive())
        self.assertEqual(await anext(a), ("token", 2))
        with self.assertRaises(BackendError):
            await self.drain(self.stream("crash"))
        with self.assertRaises(BackendError):
            await self.drain(a)
        self.assertEqual((await self.drain(self.stream("fresh")))[0], [1, 2, 3])
        self.assertEqual(self.backend.metrics.subprocess_restarts_total, 1)

    async def test_ack_timeout_releases_slow_client(self):
        self.backend.config.ack_timeout_s = 0.05
        slow = self.stream("slow")
        await anext(slow)

        async def released():
            while self.backend.has_active_request():
                await asyncio.sleep(0.01)

        await asyncio.wait_for(released(), 2)
        self.assertTrue((await self.drain(slow))[1].cancelled)
        self.assertTrue(self.backend.is_alive())

    def ignore_cancels(self):
        self.backend.config.cancel_timeout_s = 0.05
        self.backend.config.binary.write_text(
            FAKE_NATIVE.replace("        active.pop(h)\n", "        continue\n")
        )

    async def test_cancel_watchdog_reaps_before_reusing_slots(self):
        self.ignore_cancels()
        held = [self.stream(f"held{i}") for i in range(3)]
        await asyncio.gather(*(anext(s) for s in held))
        pid = self.backend._proc.pid
        for i in range(3):
            self.assertTrue(self.backend.cancel_request(f"held{i}", "ws"))
        later = asyncio.create_task(self.drain(self.stream("later", 50)))
        for _, result in await asyncio.gather(*(self.drain(s) for s in held)):
            self.assertTrue(result.cancelled)
        self.assertEqual((await later)[0], [50, 51, 52])
        self.assertNotEqual(self.backend._proc.pid, pid)
        self.assertEqual(self.backend.metrics.subprocess_restarts_total, 1)

    async def test_watchdog_drains_healthy_peer_and_preserves_queue(self):
        self.ignore_cancels()
        slow, peer = self.stream("slow"), self.stream("peer")
        await asyncio.gather(anext(slow), anext(peer))
        self.backend.cancel_request("slow", "ws")
        await asyncio.sleep(0.12)
        later = asyncio.create_task(self.drain(self.stream("later")))
        await self.wait_queued(1)
        self.assertEqual((await self.drain(peer))[0], [2, 3])
        self.assertTrue((await self.drain(slow))[1].cancelled)
        self.assertEqual((await later)[0], [1, 2, 3])
        self.assertEqual(self.backend.metrics.subprocess_restarts_total, 1)

    async def test_http_fifo_and_cancel_before_native_submission(self):
        from tests.test_server import SERVER_DEPS_AVAILABLE, FakeTokenizer

        if not SERVER_DEPS_AVAILABLE:
            self.skipTest("gateway dependencies unavailable")
        import httpx

        from tools import server

        started, release = threading.Event(), threading.Event()

        class SlowTokenizer(FakeTokenizer):
            def encode(self, text, **kwargs):
                if "slow_input" in text:
                    started.set()
                    release.wait(5)
                return super().encode(text, **kwargs)

        template = self.backend.config.binary.parent / "template.jinja"
        template.write_text("{{ messages|tojson }}<|start|>assistant")
        app = server.create_app(
            backend=self.backend,
            tokenizer=SlowTokenizer(),
            model_name="muse-test",
            chat_template=server.MetaAtemTemplate(template),
            auth=server.ApiKeyAuth({"key-a": "alpha", "key-b": "beta"}),
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers={"x-api-key": "key-a"},
        ) as client:

            async def send(tag, text, session="same", responses=False):
                endpoint = "responses" if responses else "chat/completions"
                body = (
                    {"input": text}
                    if responses
                    else {"messages": [{"role": "user", "content": text}]}
                )
                return await client.post(
                    "/v1/" + endpoint,
                    headers={"x-request-id": tag},
                    json={"session_id": session, "model": "muse-test", **body},
                )

            for cancel in (False, True):
                started.clear()
                release.clear()
                first = asyncio.create_task(send("a", "slow_input", responses=cancel))
                try:
                    self.assertTrue(await asyncio.to_thread(started.wait, 2))
                    second = asyncio.create_task(
                        send("b", "fast", responses=not cancel)
                    )
                    self.assertEqual(
                        (await send("c", "fast", "other")).status_code, 200
                    )
                    self.assertFalse(second.done())
                    if cancel:
                        url = "/v1/requests/a/cancel"
                        self.assertEqual(
                            (
                                await client.post(url, headers={"x-api-key": "key-b"})
                            ).status_code,
                            404,
                        )
                        self.assertEqual((await client.post(url)).status_code, 200)
                        self.assertEqual(
                            (await asyncio.wait_for(first, 2)).status_code, 499
                        )
                finally:
                    release.set()
                self.assertEqual((await first).status_code, 499 if cancel else 200)
                self.assertEqual((await second).status_code, 200)
                entries = self.backend.recent_requests_snapshot()
                self.assertEqual(
                    [r["request_id"] for r in entries[:2]],
                    ["b", "c" if cancel else "a"],
                )

    async def test_workspace_dashboard_and_http_cancel(self):
        from tests.test_server import SERVER_DEPS_AVAILABLE, FakeTokenizer

        if not SERVER_DEPS_AVAILABLE:
            self.skipTest("gateway dependencies unavailable")
        import httpx

        from tools import server

        template = self.backend.config.binary.parent / "template.jinja"
        template.write_text("{{ messages|tojson }}<|start|>assistant")
        app = server.create_app(
            backend=self.backend,
            tokenizer=FakeTokenizer(),
            model_name="muse-test",
            chat_template=server.MetaAtemTemplate(template),
            auth=server.ApiKeyAuth({"key-a": "alpha", "key-b": "beta"}),
            response_store=server.ResponseStore(max_entries=16),
        )
        streams = [
            self.stream("a", workspace="alpha"),
            self.stream("b", workspace="beta"),
        ]
        await asyncio.gather(*(anext(s) for s in streams))
        blocked = self.stream("private-wait", workspace="alpha", session="a")
        self.addAsyncCleanup(blocked.aclose)
        queued = asyncio.create_task(anext(blocked))
        await self.wait_queued(1)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers={"x-api-key": "key-b"},
        ) as client:
            state = (await client.get("/dashboard/api/state")).json()
            self.assertEqual([s["request_id"] for s in state["active_slots"]], ["b"])
            self.assertEqual(state["active_request"]["request_id"], "b")
            self.assertNotIn("active_slots", state["health"]["engine"])
            self.assertEqual(state["waiting_requests"], [])
            self.assertEqual(state["timeseries"], [])
            self.assertTrue(self.backend.cancel_request("private-wait", "alpha"))
            self.assertEqual((await queued)[0], "final")
            self.assertEqual(
                (await client.post("/v1/requests/a/cancel")).status_code, 404
            )
            self.assertEqual(
                (await client.post("/v1/requests/b/cancel")).status_code, 200
            )
        self.assertTrue((await self.drain(streams[1]))[1].cancelled)
        self.assertFalse((await self.drain(streams[0]))[1].cancelled)

    def test_config(self):
        self.assertNotIn("--batch-slots", EngineConfig().build_command())
        cmd = self.backend.config.build_command()
        self.assertEqual(cmd[cmd.index("--batch-slots") + 1], "3")
        with self.assertRaises(ValueError):
            EngineConfig(batch_slots=4)
        with self.assertRaisesRegex(ValueError, "budget"):
            EngineConfig(batch_slots=2)
        with self.assertRaisesRegex(ValueError, "chunk"):
            EngineConfig(batch_slots=2, chunk=16, kv_cache_vram_mib=1024)
        with self.assertRaisesRegex(ValueError, "prompt lookup"):
            EngineConfig(batch_slots=3, prompt_lookup=True, kv_cache_vram_mib=1024)
