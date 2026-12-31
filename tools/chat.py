"""Interactive or one-shot text generation CLI backed by muse-run and pinned tokenizer.json."""

import argparse
from collections import deque
import json
import os
import subprocess
import sys
from pathlib import Path

from tokenizers import Tokenizer

if __package__:
    from .model_dir import DEFAULT_BINARY, ResolvedModelPaths, resolve_model_paths
    from .sampling import add_sampling_args
else:
    from model_dir import DEFAULT_BINARY, ResolvedModelPaths, resolve_model_paths
    from sampling import add_sampling_args


def engine_command(args):
    cmd = [
        str(args.binary),
        "--model",
        str(args.model),
        "--mode",
        args.mode,
        "--kv-mode",
        args.kv_mode,
        "--capacity",
        str(args.capacity),
        "--chunk",
        str(args.chunk),
        "--max-tokens",
        str(args.max_tokens),
        "--temp",
        str(args.temp),
        "--top-k",
        str(args.top_k),
        "--top-p",
        str(args.top_p),
        "--seed",
        str(args.seed),
    ]
    if args.adaptive_split_k:
        cmd.append("--adaptive-split-k")
    if args.trace:
        cmd.append("--trace")
    if args.no_graph:
        cmd.append("--no-graph")
    return cmd


def run_interactive(args, tok: Tokenizer, env: dict):
    cmd = engine_command(args) + ["--serve", "--warmup"]
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None if args.trace else subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    import threading

    stderr_tail: deque[str] = deque(maxlen=64)

    def _drain_stderr():
        if proc.stderr:
            try:
                for _line in proc.stderr:
                    stderr_tail.append(_line)
                    print(_line, end="", file=sys.stderr, flush=True)
            except Exception:
                pass

    if proc.stderr:
        threading.Thread(target=_drain_stderr, daemon=True).start()
    session_ids: list[int] = []
    pending_reset = False
    print(
        "Muse interactive session ready (commands: /reset, /quit).",
        file=sys.stderr,
        flush=True,
    )
    try:
        while True:
            try:
                user_text = input("> ").strip()
            except EOFError:
                break
            if not user_text:
                continue
            if user_text in ("/quit", "/exit"):
                break
            if user_text == "/reset":
                session_ids.clear()
                pending_reset = True
                print("[session reset]", file=sys.stderr, flush=True)
                continue

            enc = tok.encode(user_text, add_special_tokens=False)
            if not session_ids:
                ids = ([] if args.no_bos else [200000]) + list(enc.ids)
            else:
                ids = session_ids + list(enc.ids)

            req = {
                "ids": ids,
                "max_tokens": args.max_tokens,
                "temp": args.temp,
                "top_k": args.top_k,
                "top_p": args.top_p,
                "seed": args.seed,
                "reset": pending_reset,
            }
            pending_reset = False
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps(req) + "\n")
            proc.stdin.flush()

            res = None
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"muse-run --serve exited unexpectedly: {''.join(stderr_tail)}")
                line = line.strip()
                if line.startswith("{"):
                    res = json.loads(line)
                    break

            if "error" in res:
                print(f"Error: {res['error']}", file=sys.stderr, flush=True)
                continue
            out_ids = res["out_ids"]
            text = tok.decode(out_ids, skip_special_tokens=True)
            print(text, flush=True)
            print(
                f"[stats] mode={res['mode']} reused_skip={res['prompt_tokens'] - res['prefill_tokens_run']} "
                f"ttft={res['ttft_ms']:.1f}ms decode={res['decode_tok_s']:.2f} tok/s "
                f"p50={res['decode_p50_ms']:.2f}ms graphs={res['graph_replays']}",
                file=sys.stderr,
                flush=True,
            )
            # Keep accepted prefix (drop trailing EOS/EOT if present so session can continue cleanly).
            clean_out = [x for x in out_ids if x not in (200001, 200008)]
            session_ids = ids + clean_out
    finally:
        if proc.stdin:
            proc.stdin.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except Exception:
                    pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", help="Input prompt text")
    parser.add_argument(
        "-m",
        "--model",
        type=Path,
        default=None,
        help="Local model directory or glimmer-target.mi50 path",
    )
    parser.add_argument(
        "-hf",
        "--hf-repo",
        default=None,
        help="Hugging Face repo ID (e.g. tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50 or user/repo@rev)",
    )
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument(
        "--mode", choices=("grouped",), default="grouped"
    )
    parser.add_argument(
        "--kv-mode", choices=("fp16", "q4"), default="q4"
    )
    parser.add_argument("--max-tokens", type=int, default=64)
    add_sampling_args(parser)
    parser.add_argument("--seed", type=int, default=906)
    parser.add_argument("--capacity", type=int, default=8192)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--no-bos", action="store_true")
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--trace", action="store_true", help="Write layer timings to stderr")
    parser.add_argument(
        "--adaptive-split-k", action="store_true",
        help="Parallelize single-token attention. Floating-point reordering may change output tokens.",
    )
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def resolve_cli_model_paths(args: argparse.Namespace) -> ResolvedModelPaths:
    return resolve_model_paths(
        model=args.model,
        hf_repo=args.hf_repo,
        tokenizer=args.tokenizer,
        include_assistant=False,
        include_vision=False,
    )


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        resolved = resolve_cli_model_paths(args)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.error(str(exc))
    args.model = resolved.model
    args.tokenizer = resolved.tokenizer

    tok = Tokenizer.from_file(str(args.tokenizer))
    env = os.environ.copy()
    env.pop("HSA_OVERRIDE_GFX_VERSION", None)

    if args.interactive:
        run_interactive(args, tok, env)
        return

    if not args.prompt:
        args.prompt = sys.stdin.read().strip()
    if not args.prompt:
        parser.error("prompt cannot be empty")

    enc = tok.encode(args.prompt, add_special_tokens=False)
    ids = ([] if args.no_bos else [200000]) + list(enc.ids)

    cmd = engine_command(args) + ["--ids", ",".join(map(str, ids)), "--bench"]
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, text=True, check=True)
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    out_ids = res["out_ids"]
    text = tok.decode(out_ids, skip_special_tokens=True)
    res["prompt"] = args.prompt
    res["text"] = text
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(text)
        print(
            f"\n[stats] mode={res['mode']} cold_start={res['cold_start_ms']:.1f}ms "
            f"ttft={res['ttft_ms']:.1f}ms prefill={res['prefill_tok_s']:.1f} tok/s "
            f"decode={res['decode_tok_s']:.2f} tok/s vram={res['peak_vram_mib']}/{res['total_vram_mib']} MiB",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
