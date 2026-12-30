"""Stdlib-only unit tests for tools/atem.py and tools/serve_backend.py."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from tools import atem, serve_backend


class ServeBackendStdlibTests(unittest.TestCase):
    def test_engine_config_defaults_and_flags(self) -> None:
        cfg = serve_backend.EngineConfig()
        self.assertEqual(cfg.chunk, 512)
        default_cmd = cfg.build_command()
        self.assertEqual(default_cmd[default_cmd.index("--chunk") + 1], "512")
        self.assertIn("--serve", default_cmd)
        self.assertNotIn("--assistant", default_cmd)

        adv = serve_backend.EngineConfig(
            prompt_lookup=True,
            agent_checkpoints=True,
            draft_policy="cost",
            kv_cache_tail_checkpoint=True,
            kv_cache_vram_mib=2048,
            assistant=Path("assistant.mi50"),
            draft_block="8",
            spec_draft_sampling="probabilistic",
        )
        cmd = adv.build_command()
        for flag in (
            "--prompt-lookup",
            "--agent-checkpoints",
            "--kv-cache-tail-checkpoint",
            "--draft-policy",
            "--assistant",
            "--draft-block",
        ):
            self.assertIn(flag, cmd)
        self.assertEqual(cmd[cmd.index("--kv-cache-vram-mib") + 1], "2048")
        self.assertEqual(cmd[cmd.index("--draft-policy") + 1], "cost")
        self.assertEqual(cmd[cmd.index("--spec-draft-sampling") + 1], "probabilistic")
        self.assertEqual(cmd[cmd.index("--draft-block") + 1], "8")

        with self.assertRaisesRegex(ValueError, "cache budget"):
            serve_backend.EngineConfig(
                kv_cache_tail_checkpoint=True,
                kv_cache_ram_mib=0,
                kv_cache_vram_mib=0,
            )

        inv_cfg = serve_backend.EngineConfig(adaptive_split_k=True, fuse_gate_up=True, inv_shift=8, inv_compact=True)
        inv_cmd = inv_cfg.build_command()
        self.assertIn("--fuse-gate-up", inv_cmd)
        self.assertIn("--inv-compact", inv_cmd)
        self.assertEqual(inv_cmd[inv_cmd.index("--inv-shift") + 1], "8")
        with self.assertRaisesRegex(ValueError, "fuse-gate-up"):
            serve_backend.EngineConfig(fuse_gate_up=True)
        with self.assertRaisesRegex(ValueError, "inv-compact"):
            serve_backend.EngineConfig(inv_compact=True)
        with self.assertRaisesRegex(ValueError, "inv-compact"):
            serve_backend.EngineConfig(inv_compact=True, adaptive_split_k=True, kv_mode="q8")
        with self.assertRaisesRegex(ValueError, "inv-shift"):
            serve_backend.EngineConfig(inv_shift=10)

        self.assertEqual(serve_backend.EngineConfig().ack_timeout_s, 30.0)

    def test_declarative_metrics_and_request_entry(self) -> None:
        cfg = serve_backend.EngineConfig(kv_cache_ram_mib=1024, kv_cache_vram_mib=256)
        metrics = serve_backend.MetricsSnapshot()
        metrics.requests_total = 1
        metrics.requests_succeeded = 1

        stats = {
            "prompt_tokens": 100,
            "prefill_tokens_run": 40,
            "generated_tokens": 12,
            "ttft_ms": 12.345,
            "prefill_tok_s": 320.5,
            "decode_tok_s": 30.125,
            "decode_p50_ms": 33.111,
            "decode_p95_ms": 34.999,
            "peak_vram_mib": 14000,
            "total_vram_mib": 32768,
            "cache_bytes": 4096,
            "vram_cache_bytes": 2048,
            "vram_hits": 3,
            "ram_hits": 2,
            "vram_demotions": 1,
            "evictions": 4,
            "save_ms": 1.256,
            "restore_ms": 0.754,
            "suffix_ms": 0.556,
            "lookup_hits": 5,
            "draft_source": "lookup",
            "spec_sampling_mode": "off",
            "spec_speedup": None,
            "verify_ms": None,
            "accepted_tokens": 7,
            "verified_emitted": 13,
            "standalone_tokens": 2,
            "dflash": True,
            "dflash_cycles": 6,
            "dflash_accept_rate": 0.66666,
            "dflash_mean_tokens_per_cycle": 3.456,
            "dflash_block_transitions": 2,
            "dflash_bypass_steps": 1,
        }
        serve_backend.record_final_stats(metrics, stats, prompt_fallback=100)
        self.assertEqual(metrics.prefill_cache_hit_tokens_total, 60)
        self.assertTrue(metrics.last_dflash_active)
        self.assertEqual(metrics.last_dflash_cycles, 6)
        self.assertEqual(metrics.last_speculation["lookup_hits"], 5)
        self.assertIsNone(metrics.last_speculation["spec_speedup"])
        self.assertIsNone(metrics.last_speculation["verify_ms"])
        self.assertEqual(metrics.last_speculation["accepted_tokens"], 7)
        self.assertEqual(metrics.last_speculation["verified_emitted"], 13)
        self.assertEqual(metrics.last_speculation["standalone_tokens"], 2)

        # Last-request metrics must not report a previous verification.
        serve_backend.record_final_stats(
            metrics,
            {"prompt_tokens": 20, "prefill_tokens_run": 20, "generated_tokens": 5},
            prompt_fallback=20,
        )
        self.assertFalse(metrics.last_dflash_active)
        self.assertEqual(metrics.last_dflash_cycles, 0)

        entry = serve_backend.build_request_entry(
            request_id="req_1",
            endpoint="/v1/chat/completions",
            session_id="sess_1",
            workspace_id="ws_1",
            model="muse-test",
            status="completed",
            prompt_tokens=100,
            queue_ms=1.119,
            tokenizer_ms=2.224,
            stats=stats,
        )
        self.assertIsNone(entry["verify_ms"])
        self.assertEqual(entry["cached_tokens"], 60)
        self.assertEqual(entry["ttft_ms"], 12.35)
        self.assertEqual(entry["vram_hits"], 3)
        self.assertEqual(entry["dflash_accept_rate"], 0.6667)
        self.assertEqual(entry["dflash_mean_tokens_per_cycle"], 3.46)
        self.assertEqual(entry["queue_ms"], 1.12)
        self.assertEqual(entry["tokenizer_ms"], 2.22)

        d = serve_backend.build_metrics_dict(
            config=cfg,
            metrics=metrics,
            alive=True,
            active=False,
            queued=0,
            tokenizer_ms=2.2,
            queue_ms=1.1,
            suffix_ms=0.5,
            responses_in_ram=7,
        )
        self.assertEqual(d["alive"], 1)
        self.assertEqual(d["cache_bytes"], 4096)
        self.assertEqual(d["evictions"], 4)
        self.assertEqual(d["dflash_active"], 0)
        self.assertEqual(d["responses_in_ram"], 7)

        prom = serve_backend.format_metrics_prometheus(d, metrics)
        self.assertIn("muse_engine_alive 1", prom)
        self.assertIn("muse_requests_succeeded_total 1", prom)
        self.assertIn("muse_kv_cache_bytes 4096", prom)
        self.assertIn("muse_kv_cache_vram_hits 3", prom)
        self.assertIn("muse_kv_cache_evictions 4", prom)
        self.assertIn("muse_dflash_cycles 0", prom)
        self.assertIn("muse_responses_in_ram 7", prom)
        metrics.last_speculation = {"verify_ms": None}
        self.assertNotIn("muse_verify_ms", serve_backend.format_metrics_prometheus(d, metrics))
        metrics.last_speculation = {"verify_ms": 0.0}
        self.assertIn("muse_verify_ms 0.0", serve_backend.format_metrics_prometheus(d, metrics))
        metrics.last_speculation = {}

        health = serve_backend.build_health(
            config=cfg,
            metrics=metrics,
            alive=True,
            pid=1234,
            busy=False,
            queued=0,
            responses_in_ram=7,
        )
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["engine"]["chunk"], 512)
        self.assertEqual(health["responses_in_ram"], 7)

        backend = serve_backend.MuseServeBackend(cfg)
        self.assertIsInstance(backend, serve_backend.GenerationBackend)
        self.assertFalse(backend.has_active_request())

    def test_no_assistant_verification_on_cooldown_or_lookup_only(self) -> None:
        metrics = serve_backend.MetricsSnapshot()
        for cycles in (0, 4):
            stats = {
                "dflash": True,
                "dflash_cycles": cycles,
                "lookup_hits": cycles,
                "spec_fallback_reason": "cooldown" if not cycles else "",
            }
            serve_backend.record_final_stats(metrics, stats, 10)
            self.assertFalse(metrics.last_dflash_active)
            self.assertEqual(metrics.last_dflash_cycles, 0)
            self.assertEqual(metrics.last_speculation["lookup_hits"], cycles)
            self.assertEqual(
                metrics.last_speculation["spec_fallback_reason"],
                stats["spec_fallback_reason"],
            )

    def test_token_ack_stop_request_and_encode_error_no_kill(self) -> None:
        import asyncio, os, sys, tempfile
        script = '''import json, os, sys
for line in sys.stdin:
    if not line.strip(): continue
    req=json.loads(line)
    toks=[101,102]
    out=[]
    for t in toks:
        out.append(t)
        print(json.dumps({"request_id":req["request_id"],"token":t,"ack":True}),flush=True)
        if req.get("token_ack"):
            ans=sys.stdin.readline()
            if ans.strip()=="stop": break
    final={"request_id":req["request_id"],"out_ids":out,"generated_tokens":len(out),"pid":os.getpid(),"token_ack":bool(req.get("token_ack"))}
    print(json.dumps(final),flush=True)
'''
        async def run():
            with tempfile.TemporaryDirectory() as d:
                fake=Path(d)/"fake"; fake.write_text("#!"+sys.executable+"\n"+script); fake.chmod(0o755)
                marker=Path(d)/"marker"; marker.write_text("x")
                cfg=serve_backend.EngineConfig(binary=fake, model=marker, assistant=marker, spec_draft_sampling="off")
                backend=serve_backend.MuseServeBackend(cfg)
                try:
                    backend.start()
                    kw=dict(ids=[1], max_tokens=2, top_k=1, top_p=1.0, seed=1, session_id="s", workspace_id="ws")
                    # Turn 1: stop on first token
                    rid="r1"; results=[]; stopped=False
                    async for kind,val in backend.stream_generate(request_id=rid, temp=0.0, text_stops=True, **kw):
                        results.append((kind,val))
                        if kind=="token" and not stopped:
                            stopped=True
                            self.assertTrue(backend.stop_request(rid,"ws"))
                    self.assertTrue(stopped)
                    kind,val=results[-1]; self.assertEqual(kind,"final")
                    self.assertFalse(val.cancelled)
                    pid1=val.stats["pid"]
                    self.assertTrue(val.stats.get("token_ack"))
                    self.assertTrue(backend.is_alive())
                    # Turn 2: NaN temp -> BackendError, no kill
                    with self.assertRaises(serve_backend.BackendError):
                        async for _ in backend.stream_generate(request_id="r2", temp=float("nan"), **kw):
                            pass
                    self.assertTrue(backend.is_alive())
                    # Turn 3: normal, same pid
                    results=[]
                    async for kind,val in backend.stream_generate(request_id="r3", temp=0.0, **kw):
                        results.append((kind,val))
                    kind,val=results[-1]; self.assertEqual(kind,"final")
                    self.assertEqual(val.stats["pid"], pid1)
                finally:
                    backend.stop()
        asyncio.run(run())

    def test_atem_pure_python_parsers(self) -> None:
        self.assertEqual(atem.validate_safe_id("req_ok-1", "id"), "req_ok-1")
        with self.assertRaises(atem.ValidationError):
            atem.validate_safe_id("../escape", "id")

        sf = atem.StopSequenceFilter(("STOP",))
        self.assertEqual(sf.feed("hello ST"), "hello ")
        self.assertEqual(sf.feed("OP world"), "")
        self.assertTrue(sf.matched)
        self.assertEqual(sf.flush(), "")

        tools = atem.normalize_tools(
            [{"type": "function", "name": "ping", "parameters": {"type": "object"}}]
        )
        assert tools is not None
        self.assertEqual(tools[0]["function"]["name"], "ping")

        msgs = atem.responses_input_to_messages(
            [{"role": "user", "content": "hi"}], instructions="be brief"
        )
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[1]["content"], "hi")

        calls = atem.parse_atem_tool_calls(
            '<atem:function_calls><atem:invoke name="add">'
            '<atem:parameter name="a">4</atem:parameter>'
            '</atem:invoke></atem:function_calls>',
            {"add": {"properties": {"a": {"type": "integer"}}}},
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(json.loads(calls[0].arguments), {"a": 4})

        parser = atem.AtemStreamParser()
        evs = (
            parser.feed(
                "to=self<|message|>hidden<|eom|>"
                "<|start|>assistant to=user<|message|>visible<|eot|>"
            )
            + parser.finish()
        )
        self.assertEqual("".join(v for k, v in evs if k == "text"), "visible")


if __name__ == "__main__":
    unittest.main()
