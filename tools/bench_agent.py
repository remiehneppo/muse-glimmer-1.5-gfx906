"""Replay coding transcripts with a fixed tool result and one serialized GPU worker.

Run from the repo with python -m tools.bench_agent. No tools are executed.
"""

import argparse
import asyncio
import json
import math
import statistics
import time
from pathlib import Path

from .server import EngineConfig, MetaAtemTemplate, MuseServeBackend, load_tokenizer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assistant", type=Path, default=None)
    parser.add_argument(
        "--draft-block",
        choices=("adaptive", "16", "8", "4"),
        default="adaptive",
    )
    parser.add_argument("--max-tokens", type=int, default=2)
    parser.add_argument("--sessions", default="1,4,8,16,32")
    parser.add_argument("--context-file", type=Path, help="append a real UTF-8 document to each user turn")
    parser.add_argument("--capacity", type=int, default=8192)
    parser.add_argument("--vram-mib", type=int, default=0)
    return parser.parse_args(argv)


async def main(argv: list[str] | None = None):
    args = parse_args(argv)
    session_counts = tuple(int(s.strip()) for s in args.sessions.split(",") if s.strip())
    target = Path(".local/target")
    tokenizer = load_tokenizer(target / "tokenizer.json")
    template = MetaAtemTemplate(target / "chat_template.jinja")
    backend = MuseServeBackend(
        EngineConfig(
            capacity=args.capacity,
            chunk=512,
            adaptive_split_k=True,
            warmup=True,
            kv_cache_checkpoint_tokens=512,
            kv_cache_vram_mib=args.vram_mib,
            assistant=args.assistant,
            draft_block=args.draft_block,
        )
    )
    tools = [
        {
            "type": "function",
            "name": "read_file",
            "description": "Read a project file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        }
    ]
    source = Path("src/plan.hpp").read_text()
    context = "\n" + args.context_file.read_text(encoding="utf-8") if args.context_file else ""

    async def turn(group, i, tool_result):
        begin = time.perf_counter()
        messages = [
            {
                "role": "user",
                "content": f"Review context overflow handling in task {group}/{i}. Inspect the implementation in src/plan.hpp." + context,
            }
        ]
        if tool_result:
            messages.extend(
                [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": {"path": "src/plan.hpp"},
                                },
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": source},
                ]
            )
        text = template.render(
            messages, tools=tools, reasoning_effort="low", current_date="2026-12-27"
        )
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        tokenize_ms = (time.perf_counter() - begin) * 1000
        first = None
        async for kind, val in backend.stream_generate(
            ids=ids,
            max_tokens=args.max_tokens,
            temp=0,
            top_p=1,
            top_k=0,
            seed=906,
            request_id=f"req_{group}_{i}_{int(tool_result)}",
            session_id=f"s{i}",
            workspace_id=f"w{group}",
        ):
            if kind == "token" and first is None:
                first = (time.perf_counter() - begin) * 1000
            elif kind == "final":
                stats = val.stats
                return {
                    **stats,
                    "wall_ttft_ms": first,
                    "queue_ms": backend.queue_ms,
                    "tokenizer_ms": tokenize_ms,
                }
        raise RuntimeError("missing final event")

    try:
        await turn(0, 0, False)
        for count in session_counts:
            begin = time.perf_counter()
            cold = [await turn(count, i, False) for i in range(count)]
            rows = await asyncio.gather(*(turn(count, i, True) for i in range(count)))
            assert all(
                row["cached_tokens"] > 0 and row["prefill_tokens_run"] > 0
                for row in rows
            )
            summary = {
                "sessions": count,
                "cold_ttft_ms": statistics.median(r["ttft_ms"] for r in cold),
                "cold_prompt_tokens": statistics.median(r["prompt_tokens"] for r in cold),
                "elapsed_s": time.perf_counter() - begin,
                "cached_ratio": sum(r["cached_tokens"] for r in rows)
                / sum(r["prompt_tokens"] for r in rows),
            }
            for key in (
                "tokenizer_ms",
                "json_encode_ms",
                "pipe_write_ms",
                "queue_ms",
                "restore_ms",
                "save_ms",
                "suffix_ms",
                "ttft_ms",
                "wall_ttft_ms",
                "decode_tok_s",
            ):
                values = sorted(float(r.get(key, 0.0)) for r in rows)
                summary[key] = {
                    "p50": statistics.median(values),
                    "p95": values[math.ceil(0.95 * len(values)) - 1],
                }
            print(json.dumps(summary), flush=True)
    finally:
        backend.stop()


if __name__ == "__main__":
    asyncio.run(main())
