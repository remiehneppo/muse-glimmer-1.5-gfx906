"""FastAPI OpenAI-compatible gateway backed by a single `muse-run --serve` subprocess.

Supports:
- OpenAI Chat Completions API (`POST /v1/chat/completions`) with real token-level SSE streaming
- OpenAI Responses API (`POST /v1/responses`, `GET/DELETE /v1/responses/{id}`) with RAM
  `previous_response_id` state scoped per workspace
- API key -> workspace authentication (`Authorization: Bearer ...` or `x-api-key`)
- Meta ATEM chat template rendering and `<atem:function_calls>` parsing
- Private reasoning (`to=self`) exclusion from all outputs and streams
- Request cancellation via handle in multi-slot mode and `SIGUSR1` in serial mode
- Health and Prometheus/JSON metrics endpoints including KV-cache RAM telemetry
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import contextlib
import dataclasses
import hashlib
import hmac
import json
import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    StreamingResponse,
)
from pydantic import BaseModel, ConfigDict, Field
from starlette.types import ASGIApp, Receive, Scope, Send

# Re-exported module symbols for backward compatibility with existing scripts and tests.
from .atem import (  # noqa: F401
    ATEM_CLOSE,
    ATEM_OPEN,
    BODY_USER_MARKERS,
    DEFAULT_BOS_ID,
    DEFAULT_BOS_TOKEN,
    DEFAULT_EOS_ID,
    DEFAULT_EOT_ID,
    GENERATION_TAG_RE,
    HEADER_PREFIXES,
    HEADER_RE,
    REASONING_EFFORT_ALIASES,
    REASONING_EFFORT_MAP,
    SAFE_ID_RE,
    STOP_MARKERS,
    AtemStreamParser,
    BackendError,
    GatewayError,
    MetaAtemTemplate,
    ParsedToolCall,
    StopSequenceFilter,
    TokenStreamDecoder,
    ValidationError,
    _coerce_param_value,
    _could_start_any,
    _filter_tools_by_names,
    _find_first_marker,
    _normalize_cache_key,
    _normalize_messages_for_template,
    _normalize_reasoning_effort,
    _normalize_response_format,
    _normalize_stop,
    _resolve_tool_choice,
    _safe_prefix_cut,
    _serialize_responses_tools,
    extract_tool_schemas,
    new_safe_id,
    normalize_tools,
    parse_atem_tool_calls,
    responses_input_to_messages,
    validate_safe_id,
)
from .dashboard import (  # noqa: F401
    DEFAULT_DASHBOARD_HTML_PATH,
    DashboardTelemetry,
    read_dashboard_html,
)
from .inference_log import configure_logging, event
from .model_dir import (
    DEFAULT_BINARY,
    ResolvedModelPaths,
    model_dir,
    parse_optional_auto_path,
    resolve_model_paths,
)
from .sampling import add_sampling_args
from .serve_backend import (  # noqa: F401
    COUNTER_METRICS,
    DEFAULT_KV_CACHE_MAX_SESSIONS,
    DEFAULT_KV_CACHE_RAM_MIB,
    DEFAULT_KV_CACHE_VRAM_MIB,
    DEFAULT_MODEL_NAME,
    LAST_STAT_METRICS,
    MAX_QUEUED_REQUESTS,
    SPECULATION_STAT_KEYS,
    EngineConfig,
    GenerationBackend,
    GenerationResult,
    MetricSpec,
    MetricsSnapshot,
    MuseServeBackend,
    build_health,
    build_metrics_dict,
    build_request_entry,
    format_metrics_prometheus,
    record_final_stats,
)
from .vision import expand_patches, image_payload

DEFAULT_MAX_RESPONSES = 1024
SSE_KEEPALIVE_S = 15.0


async def _iter_with_keepalive(aiter, interval_s: float):
    ait = aiter.__aiter__()
    pending = asyncio.create_task(ait.__anext__())
    try:
        while True:
            done, _ = await asyncio.wait({pending}, timeout=interval_s)
            if not done:
                yield ('keepalive', None)
                continue
            try:
                item = pending.result()
            except StopAsyncIteration:
                return
            pending = asyncio.create_task(ait.__anext__())
            yield ('item', item)
    finally:
        if not pending.done():
            pending.cancel()
            with contextlib.suppress(asyncio.CancelledError, StopAsyncIteration, Exception):
                await pending
        if hasattr(ait, 'aclose'):
            with contextlib.suppress(Exception):
                await ait.aclose()


def _openai_error_response(
    status_code: int,
    message: str,
    error_type: str,
    *,
    param: str | None = None,
    code: str | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": error_type,
                "param": param,
                "code": code,
            }
        },
    )


# ---------------------------------------------------------------------------
# Auth: API key -> workspace_id
# ---------------------------------------------------------------------------


class ApiKeyAuth:
    """Constant-time API key lookup mapping each key to a validated workspace ID."""

    def __init__(
        self,
        key_to_workspace: dict[str, str] | None = None,
        *,
        allow_anonymous: bool = False,
        default_workspace: str = "default",
    ) -> None:
        self._keys: list[tuple[str, str]] = []
        for raw_key, ws in (key_to_workspace or {}).items():
            if not raw_key:
                raise ValueError("API key cannot be empty")
            self._keys.append((raw_key, validate_safe_id(ws, "workspace_id")))
        self.allow_anonymous = allow_anonymous
        self.default_workspace = validate_safe_id(default_workspace, "workspace_id")

    def authenticate(self, headers: Any) -> str:
        if self.allow_anonymous and not self._keys:
            return self.default_workspace
        token = self._extract_token(headers)
        if not token:
            raise HTTPException(
                status_code=401,
                detail={
                    "error": {
                        "message": "missing API key",
                        "type": "authentication_error",
                        "param": None,
                        "code": "missing_api_key",
                    }
                },
            )
        matched: str | None = None
        for expected_key, workspace_id in self._keys:
            if hmac.compare_digest(token.encode("utf-8"), expected_key.encode("utf-8")):
                matched = workspace_id
        if matched is None:
            raise HTTPException(
                status_code=401,
                detail={
                    "error": {
                        "message": "invalid API key",
                        "type": "authentication_error",
                        "param": None,
                        "code": "invalid_api_key",
                    }
                },
            )
        return matched

    @staticmethod
    def _extract_token(headers: Any) -> str | None:
        auth = headers.get("authorization")
        if auth:
            parts = auth.strip().split(" ", 1)
            if len(parts) == 2 and parts[0].lower() == "bearer":
                return parts[1].strip() or None
            return auth.strip() or None
        api_key = headers.get("x-api-key")
        if api_key:
            return api_key.strip() or None
        return None


def load_api_keys(
    api_keys_file: Path | None,
    inline_entries: list[str] | None,
    env_value: str | None = None,
) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if api_keys_file is not None:
        data = json.loads(api_keys_file.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "keys" in data and isinstance(data["keys"], dict):
            data = data["keys"]
        if not isinstance(data, dict):
            raise ValueError(
                "api keys file must contain a JSON object mapping key->workspace"
            )
        for k, v in data.items():
            mapping[str(k)] = validate_safe_id(str(v), "workspace_id")
    if env_value:
        env_value = env_value.strip()
        if env_value.startswith("{"):
            data = json.loads(env_value)
            if not isinstance(data, dict):
                raise ValueError(
                    "MUSE_API_KEYS JSON must be an object mapping key->workspace"
                )
            for k, v in data.items():
                mapping[str(k)] = validate_safe_id(str(v), "workspace_id")
        else:
            for item in env_value.split(","):
                item = item.strip()
                if not item:
                    continue
                if "=" not in item:
                    raise ValueError(
                        "MUSE_API_KEYS entries must have key=workspace format"
                    )
                k, v = item.split("=", 1)
                mapping[k.strip()] = validate_safe_id(v.strip(), "workspace_id")
    for entry in inline_entries or []:
        if "=" not in entry:
            raise ValueError("--api-key must use key=workspace format")
        k, v = entry.split("=", 1)
        mapping[k.strip()] = validate_safe_id(v.strip(), "workspace_id")
    return mapping


# ---------------------------------------------------------------------------
# In-memory previous_response_id store (LRU, workspace-isolated)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class StoredResponse:
    response_id: str
    workspace_id: str
    session_id: str
    messages: list[dict[str, Any]]
    response_obj: dict[str, Any]
    created_at: float
    input_items: list[dict[str, Any]] = dataclasses.field(default_factory=list)


class ResponseStore:
    """Bounded in-memory LRU store partitioned fairly per workspace."""

    def __init__(
        self, max_entries: int = DEFAULT_MAX_RESPONSES, max_bytes: int = 64 * 1024 * 1024
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._by_ws: dict[str, collections.OrderedDict[str, StoredResponse]] = {}
        self._ws_by_id: dict[str, str] = {}
        self._sizes: dict[str, int] = {}
        self._total_bytes: int = 0
        self._bytes_by_ws: dict[str, int] = {}
        self._lock = threading.Lock()

    def _remove(self, response_id: str) -> None:
        ws = self._ws_by_id.pop(response_id, None)
        size = self._sizes.pop(response_id, 0)
        self._total_bytes -= size
        if ws is not None:
            bucket = self._by_ws.get(ws)
            if bucket is not None:
                bucket.pop(response_id, None)
                if not bucket:
                    del self._by_ws[ws]
            remaining = self._bytes_by_ws.get(ws, 0) - size
            if not bucket or remaining <= 0:
                self._bytes_by_ws.pop(ws, None)
            else:
                self._bytes_by_ws[ws] = remaining

    def put(self, record: StoredResponse) -> None:
        with self._lock:
            size = len(json.dumps({"m": record.messages, "r": record.response_obj, "i": record.input_items}, ensure_ascii=False, default=str).encode("utf-8"))
            if size > self.max_bytes:
                return
            if record.response_id in self._ws_by_id:
                self._remove(record.response_id)
            bucket = self._by_ws.setdefault(record.workspace_id, collections.OrderedDict())
            bucket[record.response_id] = record
            bucket.move_to_end(record.response_id)
            self._ws_by_id[record.response_id] = record.workspace_id
            self._sizes[record.response_id] = size
            self._total_bytes += size
            self._bytes_by_ws[record.workspace_id] = self._bytes_by_ws.get(record.workspace_id, 0) + size
            while len(self._ws_by_id) > self.max_entries or self._total_bytes > self.max_bytes:
                # Evict LRU entry from the largest workspace bucket so one tenant
                # cannot starve other workspaces.
                if self._total_bytes > self.max_bytes:
                    victim_ws = max(self._by_ws, key=lambda ws: self._bytes_by_ws.get(ws, 0))
                else:
                    victim_ws = max(self._by_ws, key=lambda ws: len(self._by_ws[ws]))
                victim_bucket = self._by_ws[victim_ws]
                evicted_id, _ = victim_bucket.popitem(last=False)
                evicted_size = self._sizes.pop(evicted_id, 0)
                self._ws_by_id.pop(evicted_id, None)
                self._total_bytes -= evicted_size
                remaining = self._bytes_by_ws.get(victim_ws, 0) - evicted_size
                if not victim_bucket:
                    del self._by_ws[victim_ws]
                if not victim_bucket or remaining <= 0:
                    self._bytes_by_ws.pop(victim_ws, None)
                else:
                    self._bytes_by_ws[victim_ws] = remaining

    def get(self, response_id: str, workspace_id: str) -> StoredResponse | None:
        with self._lock:
            bucket = self._by_ws.get(workspace_id)
            if bucket is None:
                return None
            rec = bucket.get(response_id)
            if rec is None:
                return None
            bucket.move_to_end(response_id)
            return rec

    def delete(self, response_id: str, workspace_id: str) -> bool:
        with self._lock:
            bucket = self._by_ws.get(workspace_id)
            if bucket is None or response_id not in bucket:
                return False
            del bucket[response_id]
            self._ws_by_id.pop(response_id, None)
            evicted_size = self._sizes.pop(response_id, 0)
            self._total_bytes -= evicted_size
            remaining = self._bytes_by_ws.get(workspace_id, 0) - evicted_size
            if not bucket:
                del self._by_ws[workspace_id]
            if not bucket or remaining <= 0:
                self._bytes_by_ws.pop(workspace_id, None)
            else:
                self._bytes_by_ws[workspace_id] = remaining
            return True

    def __len__(self) -> int:
        with self._lock:
            return len(self._ws_by_id)


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    parallel_tool_calls: bool | None = None
    response_format: dict[str, Any] | None = None
    reasoning_effort: str | None = None
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    stop: str | list[str] | None = None
    n: int | None = Field(default=1, ge=1)
    logprobs: bool | None = None
    user: str | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    top_k: int | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0, allow_inf_nan=False)
    seed: int | None = Field(default=None, ge=0, le=2**64 - 1)
    session_id: str | None = None
    prompt_cache_key: str | None = None


class ResponsesRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    input: str | list[str | dict[str, Any]]
    instructions: str | None = None
    previous_response_id: str | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    parallel_tool_calls: bool = True
    text: dict[str, Any] | None = None
    reasoning: dict[str, Any] | None = None
    reasoning_effort: str | None = None
    stream: bool = False
    store: bool = True
    metadata: dict[str, Any] | None = None
    truncation: str | None = None
    user: str | None = None
    max_output_tokens: int | None = Field(default=None, ge=1)
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    top_k: int | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0, allow_inf_nan=False)
    seed: int | None = Field(default=None, ge=0, le=2**64 - 1)
    session_id: str | None = None
    prompt_cache_key: str | None = None


@dataclasses.dataclass(frozen=True)
class _PreparedGeneration:
    prompt_ids: list[int]
    rgb: bytes
    tokenizer_ms: float
    tool_schemas: dict[str, dict[str, Any]]
    max_tokens: int
    temp: float
    top_k: int
    top_p: float
    seed: int
    model: str
    request_id: str
    started_at: float

    def response_headers(self) -> dict[str, str]:
        ms = int(round((time.perf_counter() - self.started_at) * 1000))
        return {"X-Request-Id": self.request_id, "openai-processing-ms": str(ms)}


# ---------------------------------------------------------------------------
# SSE helpers and FastAPI app factory
# ---------------------------------------------------------------------------


def _sse_data(payload: dict[str, Any] | str) -> str:
    body = (
        payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    )
    return f"data: {body}\n\n"


def _sse_event(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _resolve_request_id(request: Request) -> str:
    raw = request.headers.get("x-request-id")
    if raw:
        return validate_safe_id(raw.strip(), "request_id")
    return new_safe_id("req")


def _resolve_session_id(
    request: Request,
    body_session_id: str | None,
    prompt_cache_key: str | None,
    fallback: str | None = None,
) -> str:
    explicit = body_session_id or request.headers.get("x-session-id")
    if explicit:
        return validate_safe_id(explicit.strip(), "session_id")
    if prompt_cache_key:
        return _normalize_cache_key(prompt_cache_key)
    if fallback:
        return validate_safe_id(fallback.strip(), "session_id")
    return new_safe_id("sess")


def _infer_finish_reason(
    out_ids: list[int],
    max_tokens: int,
    has_tool_calls: bool,
    stop_token_ids: set[int],
) -> str:
    if has_tool_calls:
        return "tool_calls"
    if len(out_ids) >= max_tokens and (
        not out_ids or out_ids[-1] not in stop_token_ids
    ):
        return "length"
    return "stop"


def load_tokenizer(tokenizer_path: Path) -> Any:
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(tokenizer_path))


def _resolve_bos_and_stops(tokenizer: Any) -> tuple[str, set[int]]:
    bos_token = DEFAULT_BOS_TOKEN
    if hasattr(tokenizer, "id_to_token"):
        tok = tokenizer.id_to_token(DEFAULT_BOS_ID)
        if isinstance(tok, str) and tok:
            bos_token = tok
    stop_ids = {DEFAULT_EOS_ID, DEFAULT_EOT_ID}
    if hasattr(tokenizer, "token_to_id"):
        for special in ("<|end_of_text|>", "<|eot|>"):
            tid = tokenizer.token_to_id(special)
            if isinstance(tid, int) and tid >= 0:
                stop_ids.add(tid)
    return bos_token, stop_ids


class PreAuthMiddleware:
    """Authenticate /v1/, /dashboard/api/ and /metrics before body parsing."""

    def __init__(self, app: ASGIApp, auth: ApiKeyAuth):
        self.app = app
        self.auth = auth

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") == "OPTIONS":
            return await self.app(scope, receive, send)
        path = scope.get("path", "")
        if path.startswith("/v1/") or path.startswith("/dashboard/api/") or path == "/metrics":
            headers = {
                k.decode("latin-1"): v.decode("latin-1")
                for k, v in scope.get("headers", [])
            }
            try:
                self.auth.authenticate(headers)
            except HTTPException as exc:
                err = exc.detail.get("error", {}) if isinstance(exc.detail, dict) else {}
                resp = _openai_error_response(
                    exc.status_code,
                    str(err.get("message", "request error")),
                    str(err.get("type", "invalid_request_error")),
                    param=err.get("param"),
                    code=err.get("code"),
                )
                await resp(scope, receive, send)
                return
        return await self.app(scope, receive, send)


@dataclasses.dataclass(eq=False)
class SessionReservation:
    """Admission order survives asynchronous image processing and tokenization."""

    session_id: str
    lane: collections.deque
    ready: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)
    preparing: asyncio.Task | None = None
    cancelled: bool = False
    dispatched: bool = False

    def __post_init__(self):
        if not self.lane:
            self.ready.set()
        self.lane.append(self)

    def release(self):
        if self in self.lane:
            self.lane.remove(self)
            if self.lane:
                self.lane[0].ready.set()

    def cancel(self):
        self.cancelled = True
        self.release()
        self.ready.set()
        if self.preparing is not None:
            self.preparing.cancel()

    async def prepare(self, coroutine):
        self.preparing = asyncio.create_task(coroutine)
        if self.cancelled:
            self.preparing.cancel()
        try:
            return await self.preparing
        except asyncio.CancelledError:
            if not self.cancelled:
                raise
            raise HTTPException(499, detail={"error": {
                "message": "request cancelled", "code": "request_cancelled",
                "type": "server_error",
            }}) from None
        finally:
            self.preparing = None


class RequestLimits:
    """Bound streamed bodies and release admission only after the ASGI response ends."""

    def __init__(self, app: ASGIApp, limit: int, admitted: dict[tuple[str, str], SessionReservation]):
        self.admitted = admitted
        self.app = app
        self.limit = limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self.limit:
                raise HTTPException(413, detail={"error": {
                    "message": f"request body exceeds {self.limit} bytes",
                    "type": "invalid_request_error", "code": "request_too_large",
                }})
            return message

        try:
            await self.app(scope, limited_receive, send)
        finally:
            key = scope.pop("muse.admission", None)
            if key is not None:
                self.admitted.pop(key).release()


_BOUNDARY_TOKENS = ("<|eot|>", "<|eom|>", "<|end_of_text|>")


def _last_boundary_end(text: str) -> int:
    end = 0
    for tok in _BOUNDARY_TOKENS:
        idx = text.rfind(tok)
        if idx >= 0:
            end = max(end, idx + len(tok))
    return end


class PromptTokenCache:
    def __init__(self, max_entries: int = 64, max_chars: int = 2_000_000, max_total_bytes: int = 128 * 1024 * 1024) -> None:
        self._max_entries = max_entries
        self._max_chars = max_chars
        self._max_total_bytes = max_total_bytes
        self._by_ws: dict[str, collections.OrderedDict[str, tuple[str, list[int], int]]] = {}
        self._bytes_by_ws: dict[str, int] = {}
        self._total_entries: int = 0
        self._total_bytes: int = 0
        self._entries: collections.OrderedDict[tuple[str, str], tuple[str, list[int]]] = collections.OrderedDict()
        self._lock = threading.Lock()

    def _evict_lru_from(self, victim_ws: str) -> None:
        bucket = self._by_ws.get(victim_ws)
        if not bucket:
            return
        session_id, (prefix_str, prefix_ids, size) = bucket.popitem(last=False)
        self._entries.pop((victim_ws, session_id), None)
        self._total_entries -= 1
        self._total_bytes -= size
        remaining = self._bytes_by_ws.get(victim_ws, 0) - size
        if not bucket:
            self._by_ws.pop(victim_ws, None)
        if not bucket or remaining <= 0:
            self._bytes_by_ws.pop(victim_ws, None)
        else:
            self._bytes_by_ws[victim_ws] = remaining

    def _store(self, key: tuple[str, str], value: tuple[str, list[int]]) -> None:
        workspace_id, session_id = key
        prefix_str, prefix_ids = value
        size = len(prefix_str.encode('utf-8')) + len(prefix_ids) * 8
        if size > self._max_total_bytes:
            return
        with self._lock:
            bucket = self._by_ws.get(workspace_id)
            if bucket is not None and session_id in bucket:
                _, _, old_size = bucket[session_id]
                bucket[session_id] = (prefix_str, list(prefix_ids), size)
                bucket.move_to_end(session_id)
                self._total_bytes += size - old_size
                self._bytes_by_ws[workspace_id] = self._bytes_by_ws.get(workspace_id, 0) + (size - old_size)
            else:
                bucket = self._by_ws.setdefault(workspace_id, collections.OrderedDict())
                bucket[session_id] = (prefix_str, list(prefix_ids), size)
                bucket.move_to_end(session_id)
                self._total_entries += 1
                self._total_bytes += size
                self._bytes_by_ws[workspace_id] = self._bytes_by_ws.get(workspace_id, 0) + size
            self._entries[key] = (prefix_str, list(prefix_ids))
            self._entries.move_to_end(key)
            while self._total_bytes > self._max_total_bytes and self._by_ws:
                victim_ws = max(self._by_ws, key=lambda ws: self._bytes_by_ws.get(ws, 0))
                self._evict_lru_from(victim_ws)
            while self._total_entries > self._max_entries and self._by_ws:
                victim_ws = max(self._by_ws, key=lambda ws: len(self._by_ws[ws]))
                self._evict_lru_from(victim_ws)

    def encode(self, tokenizer: Any, workspace_id: str, session_id: str, rendered: str) -> list[int]:
        key = (workspace_id, session_id)
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
        if cached is not None and rendered.startswith(cached[0]):
            prefix_str, prefix_ids = cached
            delta = rendered[len(prefix_str):]
            if not delta:
                return list(prefix_ids)
            rel_end = _last_boundary_end(delta)
            if rel_end > 0 and len(prefix_str) + rel_end <= self._max_chars:
                head_ids = list(tokenizer.encode(delta[:rel_end], add_special_tokens=False).ids)
                tail_ids = list(tokenizer.encode(delta[rel_end:], add_special_tokens=False).ids) if rel_end < len(delta) else []
                new_prefix = prefix_str + delta[:rel_end]
                new_prefix_ids = prefix_ids + head_ids
                self._store(key, (new_prefix, list(new_prefix_ids)))
                return new_prefix_ids + tail_ids
            delta_ids = list(tokenizer.encode(delta, add_special_tokens=False).ids)
            return prefix_ids + delta_ids
        end = _last_boundary_end(rendered)
        if end > 0 and end <= self._max_chars:
            prefix_str = rendered[:end]
            prefix_ids = list(tokenizer.encode(prefix_str, add_special_tokens=False).ids)
            tail_ids = list(tokenizer.encode(rendered[end:], add_special_tokens=False).ids) if end < len(rendered) else []
            self._store(key, (prefix_str, list(prefix_ids)))
            return prefix_ids + tail_ids
        return list(tokenizer.encode(rendered, add_special_tokens=False).ids)

    def clear(self, workspace_id: str | None = None, session_id: str | None = None) -> None:
        with self._lock:
            if workspace_id is None and session_id is None:
                self._by_ws.clear()
                self._bytes_by_ws.clear()
                self._total_entries = 0
                self._total_bytes = 0
                self._entries.clear()
            else:
                for ws in [ws for ws in self._by_ws if workspace_id is None or ws == workspace_id]:
                    bucket = self._by_ws[ws]
                    for sess in [s for s in bucket if session_id is None or s == session_id]:
                        bucket.pop(sess, None)
                        self._entries.pop((ws, sess), None)
                    if not bucket:
                        self._by_ws.pop(ws, None)
                self._bytes_by_ws = {ws: sum(size for _, _, size in bucket.values()) for ws, bucket in self._by_ws.items() if bucket}
                self._bytes_by_ws = {ws: v for ws, v in self._bytes_by_ws.items() if v > 0}
                self._total_bytes = sum(self._bytes_by_ws.values())
                self._total_entries = sum(len(bucket) for bucket in self._by_ws.values())


def create_app(
    *,
    backend: GenerationBackend,
    tokenizer: Any,
    chat_template: MetaAtemTemplate | None = None,
    auth: ApiKeyAuth | None = None,
    response_store: ResponseStore | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    lazy_start: bool = False,
    cors_origins: list[str] | None = None,
) -> FastAPI:
    bos_token, stop_ids = _resolve_bos_and_stops(tokenizer)
    template = chat_template or MetaAtemTemplate(bos_token=bos_token)
    key_auth = auth or ApiKeyAuth(allow_anonymous=False)
    store = response_store if response_store is not None else ResponseStore()
    prompt_token_cache = PromptTokenCache()
    dashboard_telemetry = DashboardTelemetry()
    active_responses: dict[str, tuple[str, str, Callable[[], dict[str, Any]]]] = {}

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        if not lazy_start:
            backend.start()
        try:
            yield
        finally:
            backend.stop()

    app = FastAPI(title="MI-Kernel Muse Gateway", lifespan=lifespan)
    app.add_middleware(PreAuthMiddleware, auth=key_auth)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins if cors_origins is not None else [],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-Id", "openai-processing-ms"],
    )
    max_body_bytes = 16 * 1024 * 1024
    admitted: dict[tuple[str, str], SessionReservation] = {}
    app.add_middleware(RequestLimits, limit=max_body_bytes, admitted=admitted)

    def admit(request: Request, workspace_id: str, request_id: str, session_id: str) -> SessionReservation:
        # One event loop owns both check and reservation. Include tokenization
        # and streaming in the lifetime of the reservation.
        key = (workspace_id, request_id)
        if key in admitted:
            raise HTTPException(409, detail={"error": {
                "message": "request ID is already in use", "type": "invalid_request_error",
                "code": "duplicate_request_id", "param": "request_id",
            }})
        active_count = getattr(backend, "active_count", backend.has_active_request)
        if len(admitted) >= MAX_QUEUED_REQUESTS + int(active_count()):
            event("queue_full", level=logging.WARNING, endpoint=request.url.path, queued=MAX_QUEUED_REQUESTS)
            raise HTTPException(429, detail={"error": {
                "message": "gateway queue is full; retry later", "type": "rate_limit_error",
                "code": "queue_full",
            }})
        lane = next((t.lane for (ws, _), t in admitted.items()
                     if ws == workspace_id and t.session_id == session_id), None)
        ticket = SessionReservation(session_id, lane if lane is not None else collections.deque())
        admitted[key] = ticket
        request.scope["muse.admission"] = key
        return ticket

    def cancel_admitted(request_id: str, workspace_id: str) -> bool:
        ticket = admitted.get((workspace_id, request_id))
        if ticket is not None and not ticket.dispatched:
            ticket.cancel()
            return True
        return backend.cancel_request(request_id, workspace_id=workspace_id)

    async def ordered_stream(ticket: SessionReservation, **options):
        while not ticket.ready.is_set():
            try:
                await asyncio.wait_for(ticket.ready.wait(), 0.2)
            except asyncio.TimeoutError:  # noqa: UP041 - Python 3.10
                if await options["is_disconnected"]():
                    return
        if ticket.cancelled:
            yield "final", GenerationResult(options["request_id"], [], {}, True)
            return
        # No suspension between releasing the next admission and entering
        # stream_generate, which registers the turn before its first await.
        ticket.dispatched = True
        ticket.release()
        async with contextlib.aclosing(backend.stream_generate(**options)) as stream:
            async for item in stream:
                yield item

    max_dashboard_streams = 8
    max_dashboard_streams_per_ws = 4
    dashboard_stream_count = 0
    dashboard_streams_by_ws: dict[str, int] = {}

    @app.middleware("http")
    async def _check_length_and_log(request: Request, call_next):
        cl = request.headers.get("content-length")
        if cl is not None:
            try:
                if int(cl) > max_body_bytes:
                    event("body_too_large", level=logging.WARNING, bytes=int(cl))
                    return _openai_error_response(
                        413,
                        f"request body exceeds {max_body_bytes} bytes",
                        "invalid_request_error",
                        code="request_too_large",
                    )
            except ValueError:
                pass
        response = await call_next(request)
        if request.url.path in ("/v1/chat/completions", "/v1/responses"):
            event("http_response", endpoint=request.url.path, status=response.status_code,
                  request_id=response.headers.get("x-request-id"),
                  level=logging.WARNING if response.status_code >= 400 else logging.DEBUG)
        return response

    app.state.shutdown_requested = lambda: False
    app.state.backend = backend
    app.state.response_store = store
    app.state.auth = key_auth

    @app.exception_handler(HTTPException)
    async def _handle_http_exc(_req: Request, exc: HTTPException) -> JSONResponse:
        if isinstance(exc.detail, dict) and isinstance(exc.detail.get("error"), dict):
            err = exc.detail["error"]
            return _openai_error_response(
                exc.status_code,
                str(err.get("message", "request error")),
                str(err.get("type", "invalid_request_error")),
                param=err.get("param"),
                code=err.get("code"),
            )
        default_type = (
            "authentication_error"
            if exc.status_code == 401
            else ("not_found_error" if exc.status_code == 404 else "invalid_request_error")
        )
        return _openai_error_response(exc.status_code, str(exc.detail), default_type)

    @app.exception_handler(RequestValidationError)
    async def _handle_req_validation(
        _req: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errs = exc.errors()
        first = errs[0] if errs else {}
        loc = first.get("loc") or ()
        if loc and loc[0] == "body":
            loc = loc[1:]
        param = ".".join(str(p) for p in loc) if loc else None
        msg = str(first.get("msg", "invalid request payload"))
        return _openai_error_response(
            400, msg, "invalid_request_error", param=param, code="invalid_value"
        )

    @app.exception_handler(ValidationError)
    async def _handle_validation(_req: Request, exc: ValidationError) -> JSONResponse:
        return _openai_error_response(
            400,
            str(exc),
            "invalid_request_error",
            param=exc.param,
            code=exc.code,
        )

    @app.exception_handler(BackendError)
    async def _handle_backend(_req: Request, exc: BackendError) -> JSONResponse:
        status, kind = {
            "duplicate_request_id": (409, "invalid_request_error"),
            "queue_full": (429, "rate_limit_error"),
        }.get(exc.code, (502, "server_error"))
        return _openai_error_response(
            status,
            str(exc),
            kind,
            param=exc.param,
            code=exc.code or "backend_error",
        )

    def details(result: GenerationResult | None) -> dict[str, int]:
        stats = result.stats if result else {}
        return {
            "cached_tokens": stats.get(
                "cached_tokens",
                max(
                    0,
                    stats.get("prompt_tokens", 0) - stats.get("prefill_tokens_run", 0),
                ),
            ),
            "cache_write_tokens": 0,
        }

    def _encode_prompt(rendered: str, workspace_id: str, session_id: str) -> list[int]:
        ids = prompt_token_cache.encode(tokenizer, workspace_id, session_id, rendered)
        if not ids or len(ids) >= backend.config.capacity:
            raise ValidationError("empty prompt or context overflow")
        return ids

    async def _prepare_generation(
        *,
        messages: list[dict[str, Any]],
        effective_tools: list[dict[str, Any]] | None,
        tool_instruction: str | None,
        response_format: dict[str, Any] | None,
        reasoning_effort: str,
        requested_max_tokens: int | None,
        body: ChatCompletionRequest | ResponsesRequest,
        request_id: str,
        req_started: float,
        workspace_id: str,
        session_id: str,
    ) -> _PreparedGeneration:
        rgb = (
            await asyncio.to_thread(image_payload, messages, True, backend.config.vision_max_tokens)
            if backend.config.vision
            else image_payload(messages, False)
        )
        render_messages = list(messages)
        if tool_instruction is not None:
            render_messages.append({"role": "developer", "content": tool_instruction})
        rendered = await asyncio.to_thread(
            template.render,
            render_messages,
            tools=effective_tools,
            response_format=response_format,
            reasoning_effort=reasoning_effort,
            add_generation_prompt=True,
        )
        started = time.perf_counter()
        prompt_ids = await asyncio.to_thread(_encode_prompt, rendered, workspace_id, session_id)
        if rgb:
            prompt_ids = expand_patches(prompt_ids, rgb)
            if len(prompt_ids) >= backend.config.capacity:
                raise ValidationError("image prompt exceeds context capacity")
        tokenizer_ms = (time.perf_counter() - started) * 1000
        tool_schemas = extract_tool_schemas(effective_tools)
        max_tokens = min(
            requested_max_tokens or backend.config.max_tokens,
            backend.config.capacity - len(prompt_ids),
        )
        return _PreparedGeneration(
            prompt_ids=prompt_ids,
            rgb=rgb,
            tokenizer_ms=tokenizer_ms,
            tool_schemas=tool_schemas,
            max_tokens=max_tokens,
            temp=backend.config.temp if body.temperature is None else body.temperature,
            top_k=backend.config.top_k if body.top_k is None else body.top_k,
            top_p=backend.config.top_p if body.top_p is None else body.top_p,
            seed=backend.config.seed if body.seed is None else body.seed,
            model=body.model or model_name,
            request_id=request_id,
            started_at=req_started,
        )

    async def _render_dashboard_html() -> HTMLResponse:
        content = await asyncio.to_thread(read_dashboard_html)
        sec_headers = {
            "Cache-Control": "no-cache",
            "Content-Security-Policy": (
                "default-src 'self'; script-src 'unsafe-inline'; "
                "style-src 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'"
            ),
            "X-Frame-Options": "DENY",
            "X-Content-Type-Options": "nosniff",
        }
        if content is None:
            return HTMLResponse(
                content="<h1>Dashboard asset missing</h1>",
                status_code=503,
                headers=sec_headers,
            )
        if key_auth.allow_anonymous and not key_auth._keys:
            content = content.replace('data-auth="required"', 'data-auth="anonymous"', 1)
        return HTMLResponse(content=content, headers=sec_headers)

    def _filter_dashboard_snapshot(
        snap: dict[str, Any], workspace_id: str
    ) -> dict[str, Any]:
        if not getattr(key_auth, "_keys", None):
            return snap
        out = dict(snap)
        active = out.get("active_request")
        if isinstance(active, dict) and active.get("workspace_id") != workspace_id:
            out["active_request"] = None
        if "active_slots" in out:
            out["active_slots"] = [a for a in out["active_slots"] if a["workspace_id"] == workspace_id]
            out["active_request"] = next(iter(out["active_slots"]), None)
        recent = out.get("recent_requests")
        if isinstance(recent, list):
            out["recent_requests"] = [
                r for r in recent if r.get("workspace_id") == workspace_id
            ]
        if len({ws for _, ws in getattr(key_auth, "_keys", [])}) > 1:
            out["timeseries"] = []
            metrics = out.get("metrics")
            if isinstance(metrics, dict):
                out["metrics"] = {k: metrics[k] for k in ("engine_alive", "kv_mode", "capacity", "kv_cache_ram_mib", "kv_cache_vram_mib", "kv_cache_max_sessions", "total_vram_mib", "peak_vram_mib") if k in metrics}
            health_copy = dict(out.get("health") or {})
            health_copy.pop("busy", None)
            health_copy.pop("queued_requests", None)
            health_copy.pop("responses_in_ram", None)
            out["health"] = health_copy
        health_copy = dict(out.get("health") or {})
        health_copy.pop("pid", None)
        if isinstance(health_copy.get("engine"), dict):
            engine_copy = dict(health_copy["engine"])
            engine_copy.pop("pid", None)
            if len({ws for _, ws in key_auth._keys}) > 1:
                for key in ("active_slots", "busy", "queued_requests"):
                    engine_copy.pop(key, None)
            health_copy["engine"] = engine_copy
        out["health"] = health_copy
        gpu_copy = dict(out.get("gpu") or {})
        gpu_copy.pop("device_path", None)
        out["gpu"] = gpu_copy
        return out

    @app.get("/")
    async def dashboard_root() -> HTMLResponse:
        return await _render_dashboard_html()

    @app.get("/dashboard")
    async def dashboard_page() -> HTMLResponse:
        return await _render_dashboard_html()

    @app.get("/dashboard/api/state")
    async def dashboard_state(request: Request) -> JSONResponse:
        workspace_id = key_auth.authenticate(request.headers)
        snap = await asyncio.to_thread(
            lambda: dashboard_telemetry.snapshot(backend, len(store), model_name, workspace_id=(workspace_id if getattr(key_auth, "_keys", None) else None))
        )
        return JSONResponse(
            content=_filter_dashboard_snapshot(snap, workspace_id),
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/dashboard/api/stream")
    async def dashboard_stream(request: Request) -> Response:
        nonlocal dashboard_stream_count
        workspace_id = key_auth.authenticate(request.headers)
        if dashboard_stream_count >= max_dashboard_streams or dashboard_streams_by_ws.get(workspace_id, 0) >= max_dashboard_streams_per_ws:
            return _openai_error_response(
                429,
                "too many concurrent dashboard streams",
                "rate_limit_error",
                code="stream_limit_exceeded",
            )

        async def _gen():
            nonlocal dashboard_stream_count
            incremented = False
            try:
                if dashboard_stream_count >= max_dashboard_streams or dashboard_streams_by_ws.get(workspace_id, 0) >= max_dashboard_streams_per_ws:
                    return
                dashboard_stream_count += 1
                dashboard_streams_by_ws[workspace_id] = dashboard_streams_by_ws.get(workspace_id, 0) + 1
                incremented = True
                while not app.state.shutdown_requested():
                    if await request.is_disconnected():
                        return
                    payload = await asyncio.to_thread(
                        lambda: dashboard_telemetry.snapshot(backend, len(store), model_name, workspace_id=(workspace_id if getattr(key_auth, "_keys", None) else None))
                    )
                    if app.state.shutdown_requested():
                        return
                    yield _sse_event(
                        "snapshot", _filter_dashboard_snapshot(payload, workspace_id)
                    )
                    delay = 0.5 if backend.has_active_request() else 1.0
                    await asyncio.sleep(delay)
            finally:
                if incremented:
                    dashboard_stream_count = max(0, dashboard_stream_count - 1)
                    dashboard_streams_by_ws[workspace_id] = max(0, dashboard_streams_by_ws.get(workspace_id, 0) - 1)
                    if dashboard_streams_by_ws.get(workspace_id, 0) <= 0:
                        dashboard_streams_by_ws.pop(workspace_id, None)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        full = backend.health(len(store))
        if getattr(key_auth, "_keys", None):
            try:
                key_auth.authenticate(request.headers)
            except HTTPException:
                return {"status": full.get("status", "ok")}
        return full

    @app.get("/metrics")
    async def metrics(request: Request, format: str | None = None) -> Response:
        key_auth.authenticate(request.headers)
        accept = request.headers.get("accept", "")
        if format == "json" or "application/json" in accept:
            return JSONResponse(content=backend.metrics_dict(len(store)))
        return PlainTextResponse(
            content=backend.metrics_prometheus(len(store)),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/v1/models")
    async def list_models(request: Request) -> dict[str, Any]:
        key_auth.authenticate(request.headers)
        return {
            "object": "list",
            "data": [
                {
                    "id": model_name,
                    "object": "model",
                    "created": int(backend.metrics.started_at),
                    "owned_by": "mi-kernel",
                }
            ],
        }

    @app.get("/v1/models/{model_id}")
    async def retrieve_model(model_id: str, request: Request) -> dict[str, Any]:
        key_auth.authenticate(request.headers)
        if model_id != model_name:
            raise HTTPException(
                status_code=404,
                detail={
                    "error": {
                        "message": f"The model '{model_id}' does not exist",
                        "type": "invalid_request_error",
                        "param": "model",
                        "code": "model_not_found",
                    }
                },
            )
        return {
            "id": model_name,
            "object": "model",
            "created": int(backend.metrics.started_at),
            "owned_by": "mi-kernel",
        }

    @app.post("/v1/requests/{request_id}/cancel")
    async def cancel_active_request(
        request_id: str, request: Request
    ) -> dict[str, Any]:
        workspace_id = key_auth.authenticate(request.headers)
        safe_req_id = validate_safe_id(request_id, "request_id")
        cancelled = cancel_admitted(safe_req_id, workspace_id)
        if not cancelled:
            raise HTTPException(
                status_code=404,
                detail={
                    "error": {
                        "message": "active request not found",
                        "type": "not_found_error",
                        "param": None,
                        "code": "not_found",
                    }
                },
            )
        return {"request_id": safe_req_id, "cancelled": True}

    @app.get("/v1/responses/{response_id}")
    async def get_response(response_id: str, request: Request) -> dict[str, Any]:
        workspace_id = key_auth.authenticate(request.headers)
        safe_id = validate_safe_id(response_id, "response_id")
        rec = store.get(safe_id, workspace_id)
        if rec is None:
            raise HTTPException(
                status_code=404,
                detail={
                    "error": {
                        "message": "response not found",
                        "type": "invalid_request_error",
                        "param": None,
                        "code": "not_found",
                    }
                },
            )
        return rec.response_obj

    @app.get("/v1/responses/{response_id}/input_items")
    async def get_response_input_items(
        response_id: str, request: Request
    ) -> dict[str, Any]:
        workspace_id = key_auth.authenticate(request.headers)
        safe_id = validate_safe_id(response_id, "response_id")
        rec = store.get(safe_id, workspace_id)
        if rec is None:
            raise HTTPException(
                status_code=404,
                detail={
                    "error": {
                        "message": "response not found",
                        "type": "invalid_request_error",
                        "param": None,
                        "code": "not_found",
                    }
                },
            )
        items = rec.input_items
        return {
            "object": "list",
            "data": items,
            "first_id": items[0].get("id") if items else None,
            "last_id": items[-1].get("id") if items else None,
            "has_more": False,
        }

    @app.post("/v1/responses/{response_id}/cancel")
    async def cancel_response(response_id: str, request: Request) -> dict[str, Any]:
        workspace_id = key_auth.authenticate(request.headers)
        safe_id = validate_safe_id(response_id, "response_id")
        active = active_responses.get(safe_id)
        if active is not None:
            active_req_id, active_ws, snapshot_fn = active
            if active_ws != workspace_id:
                raise HTTPException(
                    status_code=404,
                    detail={
                        "error": {
                            "message": "response not found",
                            "type": "invalid_request_error",
                            "param": None,
                            "code": "not_found",
                        }
                    },
                )
            cancelled = cancel_admitted(active_req_id, workspace_id)
            if not cancelled:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "error": {
                            "message": "response is no longer cancellable",
                            "type": "invalid_request_error",
                            "param": "response_id",
                            "code": "response_not_cancellable",
                        }
                    },
                )
            snap = snapshot_fn()
            snap["status"] = "cancelled"
            snap["incomplete_details"] = {"reason": "cancelled"}
            return snap
        rec = store.get(safe_id, workspace_id)
        if rec is not None:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": "Cannot cancel a completed response",
                        "type": "invalid_request_error",
                        "param": "response_id",
                        "code": "response_not_cancellable",
                    }
                },
            )
        raise HTTPException(
            status_code=404,
            detail={
                "error": {
                    "message": "response not found",
                    "type": "invalid_request_error",
                    "param": None,
                    "code": "not_found",
                }
            },
        )

    @app.delete("/v1/responses/{response_id}")
    async def delete_response(response_id: str, request: Request) -> dict[str, Any]:
        workspace_id = key_auth.authenticate(request.headers)
        safe_id = validate_safe_id(response_id, "response_id")
        if not store.delete(safe_id, workspace_id):
            raise HTTPException(
                status_code=404,
                detail={
                    "error": {
                        "message": "response not found",
                        "type": "invalid_request_error",
                        "param": None,
                        "code": "not_found",
                    }
                },
            )
        return {"id": safe_id, "object": "response.deleted", "deleted": True}

    @app.post("/v1/chat/completions")
    async def chat_completions(
        body: ChatCompletionRequest, request: Request
    ) -> Response:
        req_started = time.perf_counter()
        workspace_id = key_auth.authenticate(request.headers)
        if body.model and body.model != model_name:
            raise HTTPException(status_code=404, detail={'error': {'message': f'model {body.model!r} not found', 'type': 'not_found_error', 'param': 'model', 'code': 'model_not_found'}})
        request_id = _resolve_request_id(request)
        if getattr(body, "modalities", None) not in (None, ["text"]):
            raise ValidationError("only text output is supported", param="modalities")
        if body.n is not None and body.n != 1:
            raise ValidationError("only n=1 is supported", param="n")
        if body.logprobs:
            raise ValidationError("logprobs are not supported", param="logprobs")
        stops = _normalize_stop(body.stop)
        effective_tools, tool_instruction, _ = _resolve_tool_choice(
            body.tools, body.tool_choice
        )
        response_format = _normalize_response_format(body.response_format)
        session_id = _resolve_session_id(
            request, body.session_id, body.prompt_cache_key
        )
        reasoning_effort = _normalize_reasoning_effort(body.reasoning_effort)
        ticket = admit(request, workspace_id, request_id, session_id)
        if await request.is_disconnected():
            return _openai_error_response(499, "request cancelled", "server_error", code="request_cancelled")
        prep = await ticket.prepare(_prepare_generation(
            messages=body.messages,
            effective_tools=effective_tools,
            tool_instruction=tool_instruction,
            response_format=response_format,
            reasoning_effort=reasoning_effort,
            requested_max_tokens=body.max_completion_tokens or body.max_tokens,
            body=body,
            request_id=request_id,
            req_started=req_started,
            workspace_id=workspace_id,
            session_id=session_id,
        ))
        completion_id = new_safe_id("chatcmpl")
        created = int(time.time())
        include_usage = bool((body.stream_options or {}).get("include_usage"))
        base = {"id": completion_id, "created": created, "model": prep.model}

        async def chunks():
            decoder = TokenStreamDecoder(tokenizer)
            parser = AtemStreamParser(prep.tool_schemas)
            stop_filter = StopSequenceFilter(stops)
            yield {"role": "assistant", "content": ""}, None, None
            calls = 0
            reasoning_tokens = 0
            async for kind, val in ordered_stream(ticket,
                ids=prep.prompt_ids,
                rgb=prep.rgb,
                max_tokens=prep.max_tokens,
                temp=prep.temp,
                top_k=prep.top_k,
                top_p=prep.top_p,
                seed=prep.seed,
                request_id=request_id,
                session_id=session_id,
                workspace_id=workspace_id,
                is_disconnected=request.is_disconnected,
                tokenizer_ms=prep.tokenizer_ms,
                endpoint="/v1/chat/completions",
                text_stops=bool(stops),
                model_name=prep.model,
            ):
                if kind == "token":
                    if stop_filter.matched:
                        continue
                    was_reasoning = parser.in_reasoning
                    parts = parser.feed(decoder.push(val))
                    if not parts and (was_reasoning or parser.in_reasoning):
                        reasoning_tokens += 1
                else:
                    parts = (
                        []
                        if stop_filter.matched
                        else parser.feed(decoder.flush()) + parser.finish()
                    )
                for channel, value in parts:
                    if stop_filter.matched:
                        break
                    if channel == "tool_call":
                        call_idx = calls
                        calls += 1
                        yield (
                            {
                                "tool_calls": [
                                    {
                                        "index": call_idx,
                                        "id": value.id,
                                        "type": "function",
                                        "function": {
                                            "name": value.name,
                                            "arguments": "",
                                        },
                                    }
                                ]
                            },
                            None,
                            None,
                        )
                        yield (
                            {
                                "tool_calls": [
                                    {
                                        "index": call_idx,
                                        "function": {"arguments": value.arguments},
                                    }
                                ]
                            },
                            None,
                            None,
                        )
                    elif channel == "text":
                        filtered = stop_filter.feed(value)
                        if filtered:
                            yield {"content": filtered}, None, None
                        if stop_filter.matched:
                            stop_fn = getattr(backend, "stop_request", None)
                            if callable(stop_fn):
                                stop_fn(request_id, workspace_id)
                            else:
                                backend.cancel_request(request_id, workspace_id)
                            break
                    else:
                        yield {"commentary": value}, None, None
                if kind == "final":
                    if not stop_filter.matched:
                        tail = stop_filter.flush()
                        if tail:
                            yield {"content": tail}, None, None
                    n = val.stats.get("generated_tokens", len(val.out_ids))
                    usage = {
                        "prompt_tokens": len(prep.prompt_ids),
                        "prompt_tokens_details": details(val),
                        "completion_tokens": n,
                        "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
                        "total_tokens": len(prep.prompt_ids) + n,
                    }
                    if getattr(val, "cancelled", False) and not stop_filter.matched:
                        finish_reason = "cancelled"
                    elif calls > 0:
                        finish_reason = "tool_calls"
                    elif stop_filter.matched:
                        finish_reason = "stop"
                    else:
                        finish_reason = _infer_finish_reason(
                            val.out_ids, prep.max_tokens, bool(calls), stop_ids
                        )
                    yield {}, finish_reason, usage

        if not body.stream:
            message: dict[str, Any] = {"role": "assistant", "refusal": None}
            parts: dict[str, list[str]] = {"content": [], "commentary": []}
            tool_calls_by_idx: dict[int, dict[str, Any]] = {}
            async for delta, finish, usage in chunks():
                for key, values in parts.items():
                    if key in delta:
                        values.append(delta[key])
                for call in delta.get("tool_calls", []):
                    idx = call["index"]
                    entry = tool_calls_by_idx.get(idx)
                    if entry is None:
                        entry = {
                            "id": call.get("id", ""),
                            "type": call.get("type", "function"),
                            "function": {
                                "name": call["function"].get("name", ""),
                                "arguments": call["function"].get("arguments", ""),
                            },
                        }
                        tool_calls_by_idx[idx] = entry
                    else:
                        entry["function"]["arguments"] += call["function"].get(
                            "arguments", ""
                        )
                if finish:
                    if finish == "cancelled":
                        return _openai_error_response(499, "request cancelled", "server_error", code="request_cancelled")
                    if tool_calls_by_idx:
                        message["tool_calls"] = [
                            tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)
                        ]
                    message["content"] = "".join(parts["content"]) or (
                        None if "tool_calls" in message else ""
                    )
                    if parts["commentary"]:
                        message["commentary"] = "".join(parts["commentary"])
                    choice = {
                        "index": 0,
                        "message": message,
                        "logprobs": None,
                        "finish_reason": finish,
                    }
                    return JSONResponse(
                        headers=prep.response_headers(),
                        content={
                            **base,
                            "object": "chat.completion",
                            "choices": [choice],
                            "usage": usage,
                        },
                    )
            raise BackendError("generation interrupted")

        async def _sse_gen():
            chunk = {**base, "object": "chat.completion.chunk"}
            try:
                async for ev_kind, payload in _iter_with_keepalive(chunks(), SSE_KEEPALIVE_S):
                    if ev_kind == "keepalive":
                        yield ": keepalive\n\n"
                        continue
                    delta, finish, usage = payload
                    if finish == "cancelled":
                        yield _sse_data({"error": {"message": "request cancelled", "type": "server_error", "param": None, "code": "request_cancelled"}})
                        return
                    choice = {
                        "index": 0,
                        "delta": delta,
                        "logprobs": None,
                        "finish_reason": "stop" if finish == "cancelled" else finish,
                    }
                    ev_chunk: dict[str, Any] = {**chunk, "choices": [choice]}
                    if include_usage:
                        ev_chunk["usage"] = None
                    yield _sse_data(ev_chunk)
                    if usage and include_usage:
                        yield _sse_data({**chunk, "choices": [], "usage": usage})
            except BackendError as exc:
                yield _sse_data(
                    {
                        "error": {
                            "message": str(exc),
                            "type": "server_error",
                            "param": None,
                            "code": exc.code or "backend_error",
                        }
                    }
                )
            yield _sse_data("[DONE]")

        return StreamingResponse(
            _sse_gen(),
            media_type="text/event-stream",
            headers={
                **prep.response_headers(),
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/v1/responses")
    async def responses_endpoint(body: ResponsesRequest, request: Request) -> Response:
        req_started = time.perf_counter()
        workspace_id = key_auth.authenticate(request.headers)
        if body.model and body.model != model_name:
            raise HTTPException(status_code=404, detail={'error': {'message': f'model {body.model!r} not found', 'type': 'not_found_error', 'param': 'model', 'code': 'model_not_found'}})
        request_id = _resolve_request_id(request)
        if getattr(body, "modalities", None) not in (None, ["text"]):
            raise ValidationError("only text output is supported", param="modalities")
        effective_tools, tool_instruction, resolved_tool_choice = _resolve_tool_choice(
            body.tools, body.tool_choice
        )

        prior_messages: list[dict[str, Any]] | None = None
        prior_session_id: str | None = None
        if body.previous_response_id is not None:
            prev_id = validate_safe_id(
                body.previous_response_id, "previous_response_id"
            )
            prev = store.get(prev_id, workspace_id)
            if prev is None:
                raise HTTPException(
                    status_code=404,
                    detail={
                        "error": {
                            "message": "previous_response_id not found",
                            "type": "invalid_request_error",
                            "param": "previous_response_id",
                            "code": "not_found",
                        }
                    },
                )
            prior_messages = prev.messages
            prior_session_id = prev.session_id

        session_id = _resolve_session_id(
            request, body.session_id, body.prompt_cache_key, fallback=prior_session_id
        )
        messages = responses_input_to_messages(
            body.input,
            instructions=body.instructions,
            prior_messages=prior_messages,
        )
        stored_input_items: list[dict[str, Any]] = []
        if isinstance(body.input, str):
            stored_input_items.append(
                {
                    "id": new_safe_id("msg"),
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": body.input}],
                }
            )
        else:
            for raw_item in body.input:
                if isinstance(raw_item, str):
                    stored_input_items.append(
                        {
                            "id": new_safe_id("msg"),
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": raw_item}],
                        }
                    )
                elif isinstance(raw_item, dict):
                    item_copy = dict(raw_item)
                    item_copy.setdefault("id", new_safe_id("item"))
                    stored_input_items.append(item_copy)

        raw_text_fmt = (
            body.text.get("format") if isinstance(body.text, dict) else None
        )
        response_format = _normalize_response_format(raw_text_fmt)
        resp_text_cfg = {
            "format": raw_text_fmt
            if isinstance(raw_text_fmt, dict)
            else {"type": "text"}
        }

        reasoning_effort_raw = body.reasoning_effort
        if not reasoning_effort_raw and isinstance(body.reasoning, dict):
            eff = body.reasoning.get("effort")
            if isinstance(eff, str):
                reasoning_effort_raw = eff
        reasoning_effort = _normalize_reasoning_effort(reasoning_effort_raw)
        ticket = admit(request, workspace_id, request_id, session_id)
        if await request.is_disconnected():
            return _openai_error_response(499, "request cancelled", "server_error", code="request_cancelled")
        prep = await ticket.prepare(_prepare_generation(
            messages=messages,
            effective_tools=effective_tools,
            tool_instruction=tool_instruction,
            response_format=response_format,
            reasoning_effort=reasoning_effort,
            requested_max_tokens=body.max_output_tokens or body.max_tokens,
            body=body,
            request_id=request_id,
            req_started=req_started,
            workspace_id=workspace_id,
            session_id=session_id,
        ))
        response_id = new_safe_id("resp")
        created_at = int(time.time())
        serialized_tools = _serialize_responses_tools(effective_tools)

        async def events():
            decoder = TokenStreamDecoder(tokenizer)
            parser = AtemStreamParser(prep.tool_schemas)
            output: list[dict[str, Any]] = []
            history: list[dict[str, Any]] = []
            answer: list[str] = []
            current: dict[str, Any] | None = None
            result: GenerationResult | None = None
            reasoning_tokens = 0

            def response(status: str) -> dict[str, Any]:
                stats = result.stats if result else {}
                count = stats.get("generated_tokens", len(result.out_ids) if result else 0)
                incomplete_details: dict[str, Any] | None = None
                if status == "incomplete":
                    incomplete_details = {"reason": "max_output_tokens"}
                elif status == "cancelled":
                    incomplete_details = {"reason": "cancelled"}
                usage_obj: dict[str, Any] | None = None
                if status not in ("in_progress", "queued"):
                    usage_obj = {
                        "input_tokens": len(prep.prompt_ids),
                        "input_tokens_details": details(result),
                        "output_tokens": count,
                        "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
                        "total_tokens": len(prep.prompt_ids) + count,
                    }
                return {
                    "id": response_id,
                    "object": "response",
                    "created_at": created_at,
                    "status": status,
                    "error": None,
                    "incomplete_details": incomplete_details,
                    "instructions": body.instructions,
                    "max_output_tokens": prep.max_tokens,
                    "model": prep.model,
                    "output": output.copy(),
                    "output_text": "".join(answer),
                    "parallel_tool_calls": bool(body.parallel_tool_calls),
                    "previous_response_id": body.previous_response_id,
                    "reasoning": {"effort": reasoning_effort, "summary": None},
                    "temperature": prep.temp,
                    "text": resp_text_cfg,
                    "tool_choice": resolved_tool_choice,
                    "tools": serialized_tools,
                    "top_p": prep.top_p,
                    "truncation": body.truncation or "disabled",
                    "usage": usage_obj,
                    "metadata": body.metadata or {},
                }

            def close_message():
                nonlocal current
                if current is None:
                    return
                item = current
                current = None
                idx = len(output)
                text = item["content"][0]["text"]
                fields = {
                    "item_id": item["id"],
                    "output_index": idx,
                    "content_index": 0,
                }
                yield dict(
                    type="response.output_text.done",
                    text=text,
                    logprobs=[],
                    **fields,
                )
                yield dict(
                    type="response.content_part.done", part=item["content"][0], **fields
                )
                item["status"] = "completed"
                output.append(item)
                history.append(
                    {
                        "role": "assistant",
                        "content": text,
                        "recipient": "commentary"
                        if item["phase"] == "commentary"
                        else "user",
                    }
                )
                yield {
                    "type": "response.output_item.done",
                    "output_index": idx,
                    "item": item,
                }

            def consume(parts):
                nonlocal current
                for kind, value in parts:
                    phase = "commentary" if kind == "commentary" else "final_answer"
                    if current and (kind == "tool_call" or current["phase"] != phase):
                        yield from close_message()
                    idx = len(output)
                    if kind == "tool_call":
                        item = {
                            "id": "fc_" + value.id,
                            "type": "function_call",
                            "call_id": value.id,
                            "name": value.name,
                            "arguments": "",
                            "status": "in_progress",
                        }
                        yield {
                            "type": "response.output_item.added",
                            "output_index": idx,
                            "item": item.copy(),
                        }
                        yield {
                            "type": "response.function_call_arguments.delta",
                            "output_index": idx,
                            "item_id": item["id"],
                            "delta": value.arguments,
                        }
                        yield {
                            "type": "response.function_call_arguments.done",
                            "output_index": idx,
                            "item_id": item["id"],
                            "arguments": value.arguments,
                            "name": value.name,
                        }
                        item.update(status="completed", arguments=value.arguments)
                        output.append(item)
                        history.append(
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": value.id,
                                        "type": "function",
                                        "function": {
                                            "name": value.name,
                                            "arguments": value.arguments,
                                        },
                                    }
                                ],
                            }
                        )
                        yield {
                            "type": "response.output_item.done",
                            "output_index": idx,
                            "item": item,
                        }
                        continue
                    if current is None:
                        current = {
                            "id": new_safe_id("msg"),
                            "type": "message",
                            "role": "assistant",
                            "phase": phase,
                            "content": [],
                            "status": "in_progress",
                        }
                        yield {
                            "type": "response.output_item.added",
                            "output_index": idx,
                            "item": current.copy(),
                        }
                        part = {"type": "output_text", "text": "", "annotations": []}
                        current["content"] = [part]
                        yield {
                            "type": "response.content_part.added",
                            "item_id": current["id"],
                            "output_index": idx,
                            "content_index": 0,
                            "part": part.copy(),
                        }
                    current["content"][0]["text"] += value
                    if kind == "text":
                        answer.append(value)
                    yield {
                        "type": "response.output_text.delta",
                        "item_id": current["id"],
                        "output_index": idx,
                        "content_index": 0,
                        "delta": value,
                        "logprobs": [],
                    }

            active_responses[response_id] = (
                request_id,
                workspace_id,
                lambda: response("in_progress"),
            )
            try:
                yield {"type": "response.created", "response": response("in_progress")}
                yield {
                    "type": "response.in_progress",
                    "response": response("in_progress"),
                }
                async for kind, val in ordered_stream(ticket,
                    ids=prep.prompt_ids,
                    rgb=prep.rgb,
                    max_tokens=prep.max_tokens,
                    temp=prep.temp,
                    top_k=prep.top_k,
                    top_p=prep.top_p,
                    seed=prep.seed,
                    request_id=request_id,
                    session_id=session_id,
                    workspace_id=workspace_id,
                    is_disconnected=request.is_disconnected,
                    tokenizer_ms=prep.tokenizer_ms,
                    endpoint="/v1/responses",
                    model_name=prep.model,
                ):
                    if kind == "token":
                        was_reasoning = parser.in_reasoning
                        parts = parser.feed(decoder.push(val))
                        if not parts and (was_reasoning or parser.in_reasoning):
                            reasoning_tokens += 1
                        for ev in consume(parts):
                            yield ev
                    else:
                        result = val
                if result is None:
                    return
                for ev in consume(parser.feed(decoder.flush()) + parser.finish()):
                    yield ev
                for ev in close_message():
                    yield ev
                status = "completed"
                if result.cancelled:
                    status = "cancelled"
                elif (
                    _infer_finish_reason(
                        result.out_ids, prep.max_tokens, False, stop_ids
                    )
                    == "length"
                ):
                    status = "incomplete"
                obj = response(status)
                if body.store and status in ("completed", "incomplete"):
                    store.put(
                        StoredResponse(
                            response_id,
                            workspace_id,
                            session_id,
                            messages + history,
                            obj,
                            time.time(),
                            input_items=stored_input_items,
                        )
                    )
                yield {
                    "type": f"response.{status}",
                    "response": obj,
                }
            finally:
                active_responses.pop(response_id, None)

        if not body.stream:
            async for ev in events():
                if ev["type"] in ("response.completed", "response.incomplete", "response.cancelled"):
                    return JSONResponse(
                        content=ev["response"], headers=prep.response_headers()
                    )
            raise BackendError("generation interrupted")

        async def _resp_sse():
            seq = 0
            saw_terminal = False
            backend_error = False
            try:
                async for ev_kind, ev in _iter_with_keepalive(events(), SSE_KEEPALIVE_S):
                    if ev_kind == "keepalive":
                        yield ": keepalive\n\n"
                        continue
                    if ev.get("type") in ("response.completed", "response.incomplete", "response.cancelled", "response.failed"):
                        saw_terminal = True
                    yield _sse_event(ev["type"], dict(ev, sequence_number=seq))
                    seq += 1
            except BackendError as exc:
                backend_error = True
                yield _sse_event(
                    "response.failed",
                    {
                        "type": "response.failed",
                        "sequence_number": seq,
                        "response": {
                            "id": response_id,
                            "object": "response",
                            "status": "failed",
                            "error": {
                                "message": str(exc),
                                "type": "server_error",
                                "param": None,
                                "code": exc.code or "backend_error",
                            },
                        },
                    },
                )
            if not saw_terminal and not backend_error:
                yield _sse_event("response.failed", {"type": "response.failed", "sequence_number": seq, "response": {"id": response_id, "object": "response", "status": "failed", "error": {"message": "generation interrupted", "type": "server_error", "param": None, "code": "generation_interrupted"}}})

        return StreamingResponse(
            _resp_sse(),
            media_type="text/event-stream",
            headers={
                **prep.response_headers(),
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app


def make_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vision-max-tokens", type=int, default=1024, help="Per-image token budget (1..4096)")
    parser.add_argument("--vision-a8", action="store_true", help="Experimental W4A8/W8A8 vision GEMM (requires --vision and --adaptive-split-k)")
    parser.add_argument(
        "--vision",
        nargs="?",
        const="auto",
        type=parse_optional_auto_path,
        default=None,
        help="Native vision .mi50 path, or 'auto' (or bare --vision) from model dir / HF repo",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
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
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--chat-template", type=Path, default=None)
    parser.add_argument("--mode", choices=("grouped",), default="grouped")
    parser.add_argument("--kv-mode", choices=("fp16", "q4"), default="q4")
    parser.add_argument("--capacity", type=int, default=8192)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--batch-slots", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--max-tokens", type=int, default=512)
    add_sampling_args(parser)
    parser.add_argument("--seed", type=int, default=906)
    parser.add_argument(
        "--kv-cache-ram-mib",
        type=int,
        default=DEFAULT_KV_CACHE_RAM_MIB,
        help="Host RAM budget in MiB for parked KV sessions (default: 16384)",
    )
    parser.add_argument(
        "--kv-cache-vram-mib",
        type=int,
        default=DEFAULT_KV_CACHE_VRAM_MIB,
        help="L1 HBM2 VRAM pool budget in MiB for hot KV sessions (default: 0)",
    )
    parser.add_argument(
        "--kv-cache-max-sessions",
        type=int,
        default=DEFAULT_KV_CACHE_MAX_SESSIONS,
        help="Maximum parked KV sessions in host RAM (default: 32)",
    )
    parser.add_argument("--kv-cache-min-tokens", type=int, default=512)
    parser.add_argument("--kv-cache-block-tokens", type=int, default=512)
    parser.add_argument("--kv-cache-checkpoint-tokens", type=int, default=4096)
    parser.add_argument(
        "--kv-cache-compression", choices=["native", "lz4"], default="native"
    )
    parser.add_argument("--max-responses", type=int, default=DEFAULT_MAX_RESPONSES)
    parser.add_argument("--api-keys-file", type=Path, default=None)
    parser.add_argument(
        "--api-key",
        action="append",
        default=[],
        help="API key mapping in key=workspace format (repeatable)",
    )
    parser.add_argument("--allow-anonymous", action="store_true")
    parser.add_argument("--default-workspace", default="default")
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--adaptive-split-k", action="store_true")
    parser.add_argument("--fuse-gate-up", action="store_true")
    parser.add_argument("--inv-shift", type=int, default=None, choices=(7, 8, 9))
    parser.add_argument("--inv-compact", action="store_true")
    parser.add_argument("--adapters-dir", type=Path, default=None)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--adapter-strength", type=float, default=None)
    parser.add_argument("--prompt-lookup", action="store_true")
    parser.add_argument("--draft-policy", choices=["cost"])
    parser.add_argument("--agent-checkpoints", action="store_true")
    parser.add_argument(
        "--kv-cache-tail-checkpoint",
        action="store_true",
        help="Also save the prefix immediately before the last prefill chunk",
    )
    parser.add_argument("--profile-draft", action="store_true")
    parser.add_argument("--spec-draft-sampling", default="off",
                        choices=("off", "greedy", "probabilistic", "auto"))
    parser.add_argument(
        "--assistant",
        nargs="?",
        const="auto",
        type=parse_optional_auto_path,
        default=None,
        help="DFlash-2 assistant .mi50 path, or 'auto' (or bare --assistant) from model dir / HF repo",
    )
    parser.add_argument(
        "--draft-block",
        choices=("adaptive", "16", "8", "4"),
        default="adaptive",
    )
    parser.add_argument(
        "--cors-origin",
        action="append",
        default=[],
        help="Allowed CORS origin (repeatable; default: none)",
    )
    parser.add_argument("--cancel-timeout", type=float, default=10.0)
    parser.add_argument("--lazy-start", action="store_true")
    parser.add_argument("--trace", action="store_true", help="Time every GPU layer (bypasses HIP Graph)")
    parser.add_argument("--trace-flag", type=Path, help="Trace requests while this file exists")
    parser.add_argument("--log-file", type=Path, help="Rotating inference JSONL log (default stderr)")
    parser.add_argument("--log-level", choices=("debug", "info", "warning", "error"), default="info")
    return parser


def _gateway_server(app: FastAPI, host: str, port: int):
    import uvicorn

    config = uvicorn.Config(app, host=host, port=port, timeout_graceful_shutdown=10)
    gateway = uvicorn.Server(config)
    app.state.shutdown_requested = lambda: gateway.should_exit
    return gateway


def resolve_cli_model_paths(args: argparse.Namespace) -> ResolvedModelPaths:
    return resolve_model_paths(
        model=args.model,
        hf_repo=args.hf_repo,
        tokenizer=args.tokenizer,
        chat_template=args.chat_template,
        assistant=args.assistant,
        vision=args.vision,
        adapters_dir=args.adapters_dir,
        adapter=args.adapter,
        include_assistant=args.assistant is not None,
        include_vision=args.vision is not None,
    )


def main(argv: list[str] | None = None) -> None:
    parser = make_arg_parser()
    args = parser.parse_args(argv)
    try:
        resolved = resolve_cli_model_paths(args)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.error(str(exc))
    if resolved.assistant is not None and not resolved.assistant.is_file():
        parser.error(f"missing assistant file: {resolved.assistant}")
    if resolved.vision is not None and not resolved.vision.is_file():
        parser.error(f"missing vision file: {resolved.vision}")
    configure_logging(args.log_file, args.log_level)
    keys = load_api_keys(
        args.api_keys_file,
        args.api_key,
        os.environ.get("MUSE_API_KEYS"),
    )
    auth = ApiKeyAuth(
        keys,
        allow_anonymous=args.allow_anonymous,
        default_workspace=args.default_workspace,
    )
    manifest = json.loads(Path(__file__).with_name("target.json").read_text())["files"]
    for path, name in (
        (resolved.tokenizer, "tokenizer.json"),
        (resolved.chat_template, "chat_template.jinja"),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[name]["sha256"]:
            raise ValueError(f"unexpected Meta artifact {path}")
    tokenizer = load_tokenizer(resolved.tokenizer)
    bos_token, _ = _resolve_bos_and_stops(tokenizer)
    template = MetaAtemTemplate(
        resolved.chat_template,
        bos_token=bos_token,
    )
    config = EngineConfig(
        binary=args.binary,
        trace=args.trace,
        trace_flag=args.trace_flag,
        model=resolved.model,
        vision=resolved.vision,
        vision_a8=args.vision_a8,
        vision_max_tokens=args.vision_max_tokens,
        mode=args.mode,
        kv_mode=args.kv_mode,
        capacity=args.capacity,
        chunk=args.chunk,
        batch_slots=args.batch_slots,
        max_tokens=args.max_tokens,
        temp=args.temp,
        top_k=args.top_k,
        top_p=args.top_p,
        seed=args.seed,
        kv_cache_ram_mib=args.kv_cache_ram_mib,
        kv_cache_vram_mib=args.kv_cache_vram_mib,
        kv_cache_max_sessions=args.kv_cache_max_sessions,
        kv_cache_min_tokens=args.kv_cache_min_tokens,
        kv_cache_block_tokens=args.kv_cache_block_tokens,
        kv_cache_checkpoint_tokens=args.kv_cache_checkpoint_tokens,
        kv_cache_compression=args.kv_cache_compression,
        warmup=args.warmup,
        no_graph=args.no_graph,
        adaptive_split_k=args.adaptive_split_k,
        fuse_gate_up=args.fuse_gate_up,
        inv_shift=args.inv_shift,
        inv_compact=args.inv_compact,
        adapters_dir=resolved.adapters_dir,
        adapter=args.adapter,
        adapter_strength=args.adapter_strength,
        assistant=resolved.assistant,
        draft_block=args.draft_block,
        spec_draft_sampling=args.spec_draft_sampling,
        profile_draft=args.profile_draft,
        prompt_lookup=args.prompt_lookup,
        draft_policy=args.draft_policy,
        agent_checkpoints=args.agent_checkpoints,
        kv_cache_tail_checkpoint=args.kv_cache_tail_checkpoint,
        cancel_timeout_s=args.cancel_timeout,
    )
    app = create_app(
        backend=MuseServeBackend(config),
        tokenizer=tokenizer,
        chat_template=template,
        auth=auth,
        response_store=ResponseStore(max_entries=args.max_responses),
        model_name=args.model_name,
        lazy_start=args.lazy_start,
        cors_origins=args.cors_origin or None,
    )
    _gateway_server(app, args.host, args.port).run()


if __name__ == "__main__":
    main()
