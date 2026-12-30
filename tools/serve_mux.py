"""Multi-slot JSONL transport. One asyncio loop owns admission and all turn state."""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import json
import logging
import queue
import subprocess
import threading
import time
from typing import TYPE_CHECKING, Any

from .atem import BackendError, new_safe_id
from .inference_log import event

if TYPE_CHECKING:
    from .serve_backend import MuseServeBackend


@dataclasses.dataclass(eq=False)
class Turn:
    payload: dict[str, Any]
    rgb: bytes
    meta: dict[str, Any]
    tokenizer_ms: float
    handle: str = dataclasses.field(default_factory=lambda: new_safe_id("mux"))
    # One token awaiting consumer ACK plus a possible terminal event.
    output: asyncio.Queue = dataclasses.field(
        default_factory=lambda: asyncio.Queue(maxsize=2)
    )
    queued_at: float = dataclasses.field(default_factory=time.perf_counter)
    timer: asyncio.TimerHandle | None = None
    closing: str | None = None
    cancel_expired: bool = False
    sent: bool = False
    last_token_at: float | None = None

    @property
    def key(self) -> tuple[str, str]:
        return self.meta["workspace_id"], self.meta["request_id"]

    @property
    def session(self) -> tuple[str, str]:
        return self.meta["workspace_id"], self.meta["session_id"]

    def clear_timer(self) -> None:
        if self.timer:
            self.timer.cancel()
            self.timer = None


class ServeMux:
    """Distribute tokens by an opaque generation handle, never by a recycled slot."""

    def __init__(self, owner: MuseServeBackend):
        self.owner = owner
        self.waiting: dict[tuple[str, str], Turn] = {}
        self.active: dict[str, Turn] = {}
        self.workspaces: collections.deque[str] = collections.deque()
        self.proc: subprocess.Popen | None = None
        self.writes: queue.SimpleQueue = queue.SimpleQueue()
        self.stopped = False
        self.last: dict[str, int | float] = {}
        self._recovering = False

    def _connect(self, proc: subprocess.Popen) -> None:
        if self.proc is proc:
            return
        if self.proc is not None:
            raise BackendError("native process changed while requests were active")
        self.proc = proc
        self.writes = writes = queue.SimpleQueue()
        loop = asyncio.get_running_loop()

        def read() -> None:
            try:
                for line in proc.stdout:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    if not isinstance(obj, dict) or not isinstance(
                        obj.get("handle"), str
                    ):
                        raise TypeError("missing JSONL handle")
                    loop.call_soon_threadsafe(self._route, proc, obj)
            except (ValueError, OSError, TypeError):
                pass
            if not loop.is_closed():
                loop.call_soon_threadsafe(
                    self._failed, proc, "native stdout closed or malformed"
                )

        def write() -> None:
            try:
                while (line := writes.get()) is not None:
                    proc.stdin.write(line)
                    proc.stdin.flush()
            except (ValueError, OSError):
                if not loop.is_closed():
                    loop.call_soon_threadsafe(self._failed, proc, "native stdin closed")

        self.owner._reader_thread = threading.Thread(
            target=read, name="muse-mux-reader", daemon=True
        )
        self.owner._reader_thread.start()
        threading.Thread(target=write, name="muse-mux-writer", daemon=True).start()

    def _failed(self, proc, message: str) -> None:
        if self._recovering or proc is not self.proc:
            return
        self.proc = None
        self.writes.put(None)
        if proc.poll() is None:
            proc.kill()
        for turn in list(self.active.values()) + list(self.waiting.values()):
            self._finish(turn, {"error": message}, fatal=True)
        self.workspaces.clear()

    def shutdown(self) -> None:
        self.stopped = True
        self.writes.put(None)
        for turn in list(self.waiting.values()) + list(self.active.values()):
            self._finish(turn, {"error": "engine shutting down"}, fatal=True)

    async def _submit(self, turn: Turn) -> None:
        def encode() -> str:
            obj = dict(turn.payload, op="submit", handle=turn.handle, token_ack=True)
            if turn.rgb:
                obj["rgb_frames"] = turn.rgb.hex()
            if self.owner.config.tracing():
                obj["trace_layers"] = True
            return json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n"

        try:
            line = await asyncio.to_thread(encode)
            if turn.handle not in self.active or self.stopped:
                return
            await asyncio.to_thread(self.owner.start)
            if turn.handle not in self.active or self.stopped:
                return
            proc = self.owner._proc
            if not proc or proc.poll() is not None:
                raise BackendError("muse-run --serve failed to start")
            self._connect(proc)
            event(
                "request_start",
                request_id=turn.key[1],
                pid=proc.pid,
                queue_ms=round(1000 * (turn.meta["started_at"] - turn.queued_at), 3),
                max_tokens=turn.payload["max_tokens"],
                image=bool(turn.rgb),
            )
            self.writes.put(line)
            turn.sent = True
        except (BackendError, OSError, ValueError, TypeError, RuntimeError) as exc:
            if turn.handle in self.active:
                self._finish(turn, {"error": str(exc)})

    def _pump(self) -> None:
        if self.stopped or self._recovering:
            return
        # Drain the original process before admitting more work. Each closing
        # turn has its own timer. A healthy peer's terminal event calls us again.
        if any(t.cancel_expired for t in self.active.values()):
            if all(t.cancel_expired for t in self.active.values()):
                self._recovering = True
                proc, self.proc = self.proc, None
                self.writes.put(None)
                task = asyncio.create_task(self._recover(proc))
                self.owner._bg_tasks.add(task)
                task.add_done_callback(self.owner._bg_tasks.discard)
            return
        if any(t.rgb for t in self.active.values()):
            return
        while self.waiting and len(self.active) < self.owner.config.batch_slots:
            busy = {t.session for t in self.active.values()}
            for _ in range(len(self.workspaces)):
                ws = self.workspaces.popleft()
                # Skip blocked sessions in this workspace without passing an
                # exclusive vision request. Iteration order preserves session FIFO.
                self.workspaces.append(ws)
                turn = next(
                    (
                        t
                        for t in self.waiting.values()
                        if t.key[0] == ws and (t.rgb or t.session not in busy)
                    ),
                    None,
                )
                if turn is not None:
                    break
            else:
                return
            if turn.rgb and busy:
                # Drain all text slots before dispatching an exclusive image.
                self.workspaces.rotate(1)
                return
            self.waiting.pop(turn.key)
            turn.meta["started_at"] = time.perf_counter()
            self.last["queue_wait_ms"] = round(
                1000 * (turn.meta["started_at"] - turn.queued_at), 3
            )
            self.active[turn.handle] = turn
            task = asyncio.create_task(self._submit(turn))
            self.owner._bg_tasks.add(task)
            task.add_done_callback(self.owner._bg_tasks.discard)
            if turn.rgb:
                return

    def _finish(self, turn: Turn, obj: dict, *, fatal: bool = False) -> None:
        from .serve_backend import GenerationResult

        turn.clear_timer()
        self.waiting.pop(turn.key, None)
        self.active.pop(turn.handle, None)
        if turn.key[0] in self.workspaces and not any(
            t.key[0] == turn.key[0] for t in self.waiting.values()
        ):
            self.workspaces.remove(turn.key[0])
        ms = 1000 * (turn.meta.get("started_at", time.perf_counter()) - turn.queued_at)
        obj["queue_ms"] = ms
        obj.setdefault("generated_tokens", turn.meta["generated_tokens"])
        obj.pop("handle", None)
        error = obj.get("error") if fatal or not turn.closing else None
        metrics = self.owner.metrics
        if error:
            metrics.requests_failed += 1
            status = "error"
            turn.output.put_nowait(("error", BackendError(str(error))))
        else:
            cancelled = turn.closing == "cancel"
            if cancelled:
                metrics.requests_cancelled += 1
                status = "cancelled"
            else:
                self.owner._record_final_stats(obj, turn.meta["prompt_tokens"])
                metrics.requests_succeeded += 1
                status = "completed"
            result = GenerationResult(
                turn.key[1], obj.get("out_ids", []), obj, cancelled
            )
            turn.output.put_nowait(("final", result))
        self.owner.queue_ms = ms
        self.owner.tokenizer_ms = turn.tokenizer_ms
        self.owner.suffix_ms = obj.get("suffix_ms", 0.0)
        self.owner._record_request_entry(
            **{
                k: turn.meta[k]
                for k in (
                    "workspace_id",
                    "session_id",
                    "request_id",
                    "model",
                    "endpoint",
                    "prompt_tokens",
                )
            },
            status=status,
            stats=obj,
            queue_ms=ms,
            tokenizer_ms=turn.tokenizer_ms,
            error_message=error,
        )
        if not fatal:
            self._pump()

    def _route(self, proc, obj: dict) -> None:
        turn = self.active.get(obj["handle"])
        if proc is not self.proc or turn is None:
            return  # late event for a cancelled/reused slot
        if obj.get("request_id", turn.key[1]) != turn.key[1]:
            self._failed(proc, "mismatched request ID in native response")
            return
        for key in ("batch_size", "active_kv_bytes", "effective_l1_bytes"):
            if key in obj:
                self.last[key] = obj[key]
        meta = turn.meta
        if "dflash_active" in obj:
            meta["dflash_active"] = bool(obj["dflash_active"])
        if obj.get("accepted"):
            if (
                not isinstance(obj.get("slot"), int)
                or not 0 <= obj["slot"] < self.owner.config.batch_slots
            ):
                self._failed(proc, "invalid slot index")
                return
            meta["slot"] = obj["slot"]
        elif "error" in obj or "out_ids" in obj:
            if "out_ids" in obj and not isinstance(obj["out_ids"], list):
                self._failed(proc, "invalid token list")
                return
            self._finish(turn, obj)
        elif "token" in obj:
            if turn.closing:
                return
            if turn.timer or not obj.get("ack") or not isinstance(obj["token"], int):
                self._failed(proc, "invalid native token/ACK sequence")
                return
            now = time.perf_counter()
            if turn.last_token_at is None:
                meta.update(phase="decoding", first_token_at=now)
                self.last["e2e_ttft_ms"] = round(1000 * (now - turn.queued_at), 3)
                event(
                    "first_token",
                    request_id=turn.key[1],
                    elapsed_ms=self.last["e2e_ttft_ms"],
                )
            else:
                self.last["inter_token_ms"] = round(
                    1000 * (now - turn.last_token_at), 3
                )
            turn.last_token_at = now
            meta["generated_tokens"] += 1
            turn.output.put_nowait(("token", obj["token"]))
            turn.timer = asyncio.get_running_loop().call_later(
                self.owner.config.ack_timeout_s, self._close, turn, "cancel"
            )
        else:
            self._failed(proc, "unknown native event")

    def _close(self, turn: Turn, reason: str) -> None:
        if turn.closing:
            return
        turn.closing = reason
        if not turn.sent:
            self._finish(turn, {})
            return
        if reason == "stop" and turn.timer:
            self.writes.put(
                json.dumps({"op": "ack", "handle": turn.handle, "ack": "stop"}) + "\n"
            )
        else:
            self.writes.put(json.dumps({"op": "cancel", "handle": turn.handle}) + "\n")
        turn.clear_timer()
        turn.timer = asyncio.get_running_loop().call_later(
            self.owner.config.cancel_timeout_s, self._slow_cancel, turn, self.proc
        )

    def _slow_cancel(self, turn: Turn, proc) -> None:
        if (
            self.stopped
            or proc is not self.proc
            or self.active.get(turn.handle) is not turn
        ):
            return
        event("cancel_timeout", level=logging.ERROR, request_id=turn.key[1])
        turn.cancel_expired = True
        self._pump()

    async def _recover(self, proc: subprocess.Popen) -> None:
        # Ignore EOF and stale callbacks from this process during recovery.
        # Never reuse the slots until wait() has confirmed process termination.
        try:
            if proc.poll() is None:
                proc.kill()
            await asyncio.to_thread(proc.wait)
        except OSError as exc:
            if proc.poll() is None:
                self.stopped = True
                for turn in list(self.active.values()) + list(self.waiting.values()):
                    self._finish(
                        turn, {"error": f"native recovery failed: {exc}"}, fatal=True
                    )
                return
        for turn in list(self.active.values()):
            self._finish(turn, {})
        self._recovering = False
        self._pump()

    def cancel(self, request_id: str, workspace_id: str | None, *, stop=False) -> bool:
        matches = [
            t
            for t in (*self.active.values(), *self.waiting.values())
            if t.key[1] == request_id and workspace_id in (None, t.key[0])
        ]
        if len(matches) != 1:
            return False
        self._close(matches[0], "stop" if stop else "cancel")
        return True

    async def stream(
        self, payload, rgb, tokenizer_ms, endpoint, model_name, disconnected
    ):
        from .serve_backend import MAX_QUEUED_REQUESTS

        meta = {k: payload[k] for k in ("workspace_id", "session_id", "request_id")}
        meta.update(
            model=model_name,
            endpoint=endpoint,
            prompt_tokens=len(payload["ids"]),
            generated_tokens=0,
            first_token_at=None,
            phase="prefilling",
        )
        turn = Turn(payload, rgb, meta, tokenizer_ms)
        if self.stopped:
            raise BackendError("engine is shutting down")
        if turn.key in self.waiting or any(
            t.key == turn.key for t in self.active.values()
        ):
            raise BackendError("duplicate request ID", code="duplicate_request_id")
        if len(self.waiting) >= MAX_QUEUED_REQUESTS:
            raise BackendError("gateway queue is full", code="queue_full")
        self.owner.metrics.requests_total += 1
        self.waiting[turn.key] = turn
        if turn.key[0] not in self.workspaces:
            self.workspaces.append(turn.key[0])
        event(
            "queued",
            request_id=turn.key[1],
            endpoint=endpoint,
            prompt_tokens=meta["prompt_tokens"],
            queued=len(self.waiting),
        )
        self._pump()
        try:
            check_at = time.monotonic() + 0.2
            while True:
                if disconnected and time.monotonic() >= check_at:
                    if await disconnected():
                        return
                    check_at = time.monotonic() + 0.2
                try:
                    kind, val = await asyncio.wait_for(turn.output.get(), 0.2)
                except asyncio.TimeoutError:  # noqa: UP041 - CTest uses Python 3.10
                    continue
                if kind == "error":
                    raise val
                if kind == "final":
                    yield kind, val
                    return
                if not turn.closing:
                    yield kind, val
                if not turn.closing and turn.handle in self.active:
                    turn.clear_timer()
                    self.writes.put(
                        json.dumps({"op": "ack", "handle": turn.handle, "ack": "next"})
                        + "\n"
                    )
        finally:
            if turn.handle in self.active or self.waiting.get(turn.key) is turn:
                self._close(turn, "cancel")
