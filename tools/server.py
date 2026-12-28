"""FastAPI OpenAI-compatible gateway backed by a serial `muse-run --serve` subprocess.

Supports:
- OpenAI Chat Completions API (`POST /v1/chat/completions`) with real token-level SSE streaming
- OpenAI Responses API (`POST /v1/responses`, `GET/DELETE /v1/responses/{id}`) with RAM
  `previous_response_id` state scoped per workspace
- API key -> workspace authentication (`Authorization: Bearer ...` or `x-api-key`)
- Meta ATEM chat template rendering and `<atem:function_calls>` parsing
- Private reasoning (`to=self`) exclusion from all outputs and streams
- `SIGUSR1` cancellation of active generation (client disconnect or cancel endpoint)
- Health and Prometheus/JSON metrics endpoints including KV-cache RAM telemetry
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import contextlib
import dataclasses
import datetime
import hashlib
import hmac
import html
import json
import logging
import os
import re
import signal
import subprocess
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from jinja2.sandbox import ImmutableSandboxedEnvironment
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger("muse.server")

DEFAULT_MODEL_NAME = "muse-glimmer-1.5-30b"
DEFAULT_BOS_TOKEN = "<|begin_of_text|>"
DEFAULT_BOS_ID = 200000
DEFAULT_EOS_ID = 200001
DEFAULT_EOT_ID = 200008
DEFAULT_KV_CACHE_RAM_MIB = 16384
DEFAULT_KV_CACHE_VRAM_MIB = 0
DEFAULT_KV_CACHE_MAX_SESSIONS = 32
DEFAULT_MAX_RESPONSES = 1024

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
GENERATION_TAG_RE = re.compile(r"\{%-?\s*(?:end)?generation\s*-?%\}")
HEADER_RE = re.compile(r"^to=([^<\r\n]+?)<\|message\|>")
INVOKE_RE = re.compile(
    r'<atem:invoke\s+name="([^"]*)"\s*>(.*?)</atem:invoke>',
    re.DOTALL,
)
PARAM_RE = re.compile(
    r'<atem:parameter\s+name="([^"]*)"\s*>(.*?)</atem:parameter>',
    re.DOTALL,
)

STOP_MARKERS: tuple[str, ...] = (
    "<|eom|>",
    "<|eot|>",
    "<|end_of_text|>",
    "<|start|>",
)
ATEM_OPEN = "<atem:function_calls>"
ATEM_CLOSE = "</atem:function_calls>"
HEADER_PREFIXES: tuple[str, ...] = (
    "<|start|>",
    "<|eom|>",
    "<|eot|>",
    "<|end_of_text|>",
    "assistant",
    "to=",
    ATEM_OPEN,
)
BODY_USER_MARKERS: tuple[str, ...] = STOP_MARKERS + (ATEM_OPEN,)
REASONING_EFFORT_MAP: dict[str, int] = {
    "low": 8,
    "medium": 32,
    "high": 256,
    "xhigh": 512,
}


class GatewayError(Exception):
    """Base error raised by gateway internals."""


class BackendError(GatewayError):
    """Error reported by `muse-run --serve` or subprocess lifecycle failure."""


class ValidationError(GatewayError):
    """Client input validation error mapped to HTTP 400."""


def validate_safe_id(value: str, field_name: str = "id") -> str:
    """Validate that an identifier contains only ASCII alphanumeric, `_`, or `-`."""
    if not isinstance(value, str) or not SAFE_ID_RE.fullmatch(value):
        raise ValidationError(
            f"invalid {field_name}: must match ^[A-Za-z0-9_-]{{1,128}}$"
        )
    return value


def new_safe_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def _safe_prefix_cut(text: str, markers: tuple[str, ...]) -> int:
    """Return index up to which `text` cannot end with a prefix of any marker."""
    max_hold = 0
    for marker in markers:
        limit = min(len(text), len(marker) - 1)
        for k in range(limit, 0, -1):
            if text.endswith(marker[:k]):
                max_hold = max(max_hold, k)
                break
    return len(text) - max_hold


def _find_first_marker(text: str, markers: tuple[str, ...]) -> tuple[int, str | None]:
    best_idx = -1
    best_marker: str | None = None
    for marker in markers:
        idx = text.find(marker)
        if idx != -1 and (best_idx == -1 or idx < best_idx):
            best_idx = idx
            best_marker = marker
    return best_idx, best_marker


def _could_start_any(text: str, prefixes: tuple[str, ...]) -> bool:
    for prefix in prefixes:
        if prefix.startswith(text) or text.startswith(prefix):
            return True
    return False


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
        token = self._extract_token(headers)
        if not token:
            if self.allow_anonymous and not self._keys:
                return self.default_workspace
            raise HTTPException(
                status_code=401,
                detail={"error": {"message": "missing API key", "type": "auth_error"}},
            )
        matched: str | None = None
        for expected_key, workspace_id in self._keys:
            if hmac.compare_digest(token.encode("utf-8"), expected_key.encode("utf-8")):
                matched = workspace_id
        if matched is None:
            raise HTTPException(
                status_code=401,
                detail={"error": {"message": "invalid API key", "type": "auth_error"}},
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
# Meta ATEM chat template rendering and function call parsing
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ParsedToolCall:
    id: str
    name: str
    arguments: str  # JSON string


def normalize_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Normalize Chat Completions and Responses API tool specs to Meta template shape."""
    if not tools:
        return None
    normalized: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            raise ValidationError("each tool definition must be an object")
        ttype = tool.get("type")
        if ttype not in ("function", "namespace"):
            raise ValidationError("only function tools are supported")
        definition = tool.get("function", tool)
        if (
            not isinstance(definition, dict)
            or not isinstance(definition.get("name"), str)
            or not definition["name"].strip()
        ):
            raise ValidationError("each tool requires a name")
        if definition.get("parameters") is not None and not isinstance(
            definition["parameters"], dict
        ):
            raise ValidationError("expected a JSON schema object for tool parameters")
        if ttype == "namespace":
            members = tool.get("tools") or []
            ns_tool = dict(tool)
            ns_tool["tools"] = normalize_tools(members) or []
            normalized.append(ns_tool)
        elif "function" in tool and isinstance(tool["function"], dict):
            normalized.append(tool)
        elif ttype == "function" or "name" in tool:
            fn: dict[str, Any] = {
                "name": tool.get("name", ""),
                "description": tool.get("description", ""),
                "parameters": tool.get("parameters") or {},
            }
            if "defer_loading" in tool:
                fn["defer_loading"] = tool["defer_loading"]
            out: dict[str, Any] = {"type": "function", "function": fn}
            if "defer_loading" in tool:
                out["defer_loading"] = tool["defer_loading"]
            normalized.append(out)
        else:
            normalized.append(tool)
    return normalized


def extract_tool_schemas(
    tools: list[dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Build function-name -> JSONSchema parameters mapping for argument type coercion."""
    schemas: dict[str, dict[str, Any]] = {}
    for tool in normalize_tools(tools) or []:
        if tool.get("type") == "namespace":
            ns_name = str(tool.get("name", ""))
            for member in tool.get("tools") or []:
                fn = member.get("function", member)
                fname = str(fn.get("name", ""))
                if ns_name and fname:
                    schemas[f"{ns_name}.{fname}"] = fn.get("parameters") or {}
        else:
            fn = tool.get("function", tool)
            fname = str(fn.get("name", ""))
            if fname:
                schemas[fname] = fn.get("parameters") or {}
    return schemas


def _normalize_messages_for_template(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Ensure tool_call arguments are dicts and strip private reasoning from history."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValidationError("each message must be an object")
        role = msg.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise ValidationError(f"unsupported message role: {role!r}")
        content = msg.get("content")
        if isinstance(content, list):
            if any(
                not isinstance(part, dict)
                or part.get("type") not in ("text", "input_text", "output_text")
                or not isinstance(part.get("text"), str)
                for part in content
            ):
                raise ValidationError("only text content is supported")
        elif content is not None and not isinstance(content, str):
            raise ValidationError("expected text content")
        item = dict(msg)
        # Never re-inject private reasoning fields into rendered prompts.
        item.pop("reasoning", None)
        item.pop("reasoning_content", None)
        if role == "assistant" and item.get("tool_calls"):
            fixed_tcs: list[dict[str, Any]] = []
            for tc in item["tool_calls"]:
                if (
                    not isinstance(tc, dict)
                    or not isinstance(tc.get("function"), dict)
                    or not tc["function"].get("name")
                ):
                    raise ValidationError("tool call requires a function name")
                tc_copy = dict(tc)
                fn = dict(tc_copy.get("function") or {})
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    args_str = args.strip()
                    if not args_str:
                        args = {}
                    else:
                        try:
                            args = json.loads(args_str)
                        except json.JSONDecodeError as exc:
                            raise ValidationError(
                                f"tool_call arguments must be valid JSON object: {exc}"
                            ) from exc
                if not isinstance(args, dict):
                    raise ValidationError(
                        "tool_call arguments must decode to a JSON object"
                    )
                fn["arguments"] = args
                tc_copy["function"] = fn
                fixed_tcs.append(tc_copy)
            item["tool_calls"] = fixed_tcs
        out.append(item)
    return out


def responses_input_to_messages(
    input_data: str | list[dict[str, Any]],
    instructions: str | None = None,
    prior_messages: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Convert Responses API input items (plus optional history) into chat messages."""
    messages: list[dict[str, Any]] = [dict(m) for m in (prior_messages or [])]
    if messages and messages[0].get("_request_instructions"):
        messages.pop(0)
    if instructions:
        if messages and messages[0].get("role") in ("system", "developer"):
            messages[0] = {
                "role": "system",
                "content": instructions,
                "_request_instructions": True,
            }
        else:
            messages.insert(
                0,
                {
                    "role": "system",
                    "content": instructions,
                    "_request_instructions": True,
                },
            )

    if isinstance(input_data, str):
        messages.append({"role": "user", "content": input_data})
        return messages

    if not isinstance(input_data, list):
        raise ValidationError("Responses API `input` must be a string or list")

    call_id_to_name: dict[str, str] = {}
    for m in messages:
        for tc in m.get("tool_calls") or []:
            tc_id = tc.get("id")
            fname = (tc.get("function") or {}).get("name")
            if tc_id and fname:
                call_id_to_name[str(tc_id)] = str(fname)

    for entry in input_data:
        if isinstance(entry, str):
            messages.append({"role": "user", "content": entry})
            continue
        if not isinstance(entry, dict):
            raise ValidationError("each item in `input` must be an object or string")
        etype = entry.get("type")
        if etype == "reasoning":
            # Exclude reasoning items completely.
            continue
        if etype == "function_call":
            call_id = str(
                entry.get("call_id") or entry.get("id") or new_safe_id("call")
            )
            name = str(entry.get("name") or "")
            if not name:
                raise ValidationError("function_call item requires `name`")
            args = entry.get("arguments", "{}")
            call_id_to_name[call_id] = name
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": args},
                        }
                    ],
                }
            )
            continue
        if etype == "function_call_output":
            call_id = str(entry.get("call_id") or "")
            output = entry.get("output", "")
            if not isinstance(output, str):
                if isinstance(output, list) and any(
                    isinstance(x, dict)
                    and x.get("type") not in ("text", "input_text", "output_text")
                    for x in output
                ):
                    raise ValidationError("only text tool outputs supported")
                output = json.dumps(output, ensure_ascii=False)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": entry.get("name")
                    or call_id_to_name.get(call_id)
                    or call_id,
                    "content": output,
                }
            )
            continue
        role = entry.get("role")
        if role:
            messages.append(
                {
                    "role": role,
                    "content": entry.get("content", ""),
                    **({"name": entry["name"]} if "name" in entry else {}),
                    **(
                        {"tool_call_id": entry["tool_call_id"]}
                        if "tool_call_id" in entry
                        else {}
                    ),
                    **(
                        {"tool_calls": entry["tool_calls"]}
                        if "tool_calls" in entry
                        else {}
                    ),
                }
            )
        else:
            raise ValidationError(f"unsupported Responses input item: {etype!r}")
    return messages


class MetaAtemTemplate:
    """Renders Meta ATEM prompts using the repo's official Jinja2 template."""

    def __init__(
        self,
        template_path: Path = Path(".local/target/chat_template.jinja"),
        *,
        bos_token: str = DEFAULT_BOS_TOKEN,
    ) -> None:
        self.bos_token = bos_token
        self.template_path = template_path
        raw = template_path.read_text(encoding="utf-8")
        # Strip HuggingFace's {% generation %} / {% endgeneration %} extension tags.
        cleaned = GENERATION_TAG_RE.sub("", raw)
        env = ImmutableSandboxedEnvironment(
            trim_blocks=False,
            lstrip_blocks=False,
            autoescape=False,
        )

        def _raise_exception(msg: str) -> None:
            raise ValidationError(msg)

        def _strftime_now(fmt: str) -> str:
            return datetime.datetime.now().strftime(fmt)

        env.globals["raise_exception"] = _raise_exception
        env.globals["strftime_now"] = _strftime_now
        self._compiled = env.from_string(cleaned)

    def render(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        reasoning_effort: str = "xhigh",
        add_generation_prompt: bool = True,
        cutoff_date: str = "2026-02-28",
        current_date: str | None = None,
    ) -> str:
        if reasoning_effort not in REASONING_EFFORT_MAP:
            raise ValidationError(
                f"Unsupported reasoning_effort: {reasoning_effort!r}. "
                f"Expected one of: {', '.join(REASONING_EFFORT_MAP)}."
            )
        norm_tools = normalize_tools(tools)
        norm_messages = _normalize_messages_for_template(messages)
        return self._compiled.render(
            bos_token=self.bos_token,
            messages=norm_messages,
            tools=norm_tools,
            response_format=response_format,
            reasoning_effort=reasoning_effort,
            add_generation_prompt=add_generation_prompt,
            cutoff_date=cutoff_date,
            current_date=current_date or datetime.datetime.now().strftime("%Y-%m-%d"),
        )


def _coerce_param_value(raw_val: str, prop_schema: dict[str, Any] | None) -> Any:
    """Coerce an ATEM parameter string according to the function's JSON schema."""
    if not prop_schema:
        stripped = raw_val.strip()
        if stripped.startswith(("{", "[")):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return raw_val
        return raw_val
    ptype = prop_schema.get("type")
    if isinstance(ptype, list):
        non_null = [t for t in ptype if t != "null"]
        if raw_val.strip() == "null" and "null" in ptype:
            return None
        ptype = non_null[0] if non_null else None
    if ptype == "string":
        return raw_val
    stripped = raw_val.strip()
    if ptype == "null" or stripped == "null":
        return None
    if ptype == "boolean":
        low = stripped.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        return raw_val
    if ptype == "integer":
        try:
            return int(stripped)
        except ValueError:
            return raw_val
    if ptype == "number":
        try:
            return float(stripped)
        except ValueError:
            return raw_val
    if ptype in ("object", "array"):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return raw_val
    return raw_val


def parse_atem_tool_calls(
    text: str,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
) -> list[ParsedToolCall]:
    """Parse all `<atem:invoke>` blocks from an ATEM tool call message."""
    schemas = tool_schemas or {}
    calls: list[ParsedToolCall] = []
    for inv in INVOKE_RE.finditer(text):
        name = html.unescape(inv.group(1)).strip()
        body = inv.group(2)
        schema = schemas.get(name) or {}
        props = schema.get("properties") if isinstance(schema, dict) else None
        props = props if isinstance(props, dict) else {}
        args: dict[str, Any] = {}
        for param in PARAM_RE.finditer(body):
            pname = html.unescape(param.group(1))
            pval = param.group(2)
            args[pname] = _coerce_param_value(pval, props.get(pname))
        calls.append(
            ParsedToolCall(
                id=new_safe_id("call"),
                name=name,
                arguments=json.dumps(args, ensure_ascii=False),
            )
        )
    return calls


class AtemStreamParser:
    """Streaming parser for Meta ATEM assistant messages.

    Emits tuples:
    - `("text", str)` and `("commentary", str)` for separate public channels
    - `("tool_call", ParsedToolCall)`: parsed function call outside `to=self`

    All content directed to `to=self` (private reasoning and planning) is strictly excluded.
    """

    def __init__(self, tool_schemas: dict[str, dict[str, Any]] | None = None) -> None:
        self.tool_schemas = tool_schemas or {}
        self._state = "header"  # "header" | "body" | "atem"
        self._recipient = ""
        self._return_recipient = "user"
        self._buf = ""

    def feed(self, chunk: str) -> list[tuple[str, Any]]:
        if not chunk:
            return []
        self._buf += chunk
        return self._drain(final=False)

    def finish(self) -> list[tuple[str, Any]]:
        return self._drain(final=True)

    def _drain(self, *, final: bool) -> list[tuple[str, Any]]:
        events: list[tuple[str, Any]] = []
        while True:
            if self._state == "header":
                progressed = self._step_header(events, final=final)
            elif self._state == "body":
                progressed = self._step_body(events, final=final)
            else:
                progressed = self._step_atem(events, final=final)
            if not progressed:
                break
        return events

    def _step_header(self, events: list[tuple[str, Any]], *, final: bool) -> bool:
        buf = self._buf
        if not buf:
            return False
        stripped = buf.lstrip(" \t\r\n")
        if stripped != buf:
            self._buf = stripped
            buf = stripped
            if not buf:
                return False

        for tok in ("<|start|>", "<|eom|>", "<|eot|>", "<|end_of_text|>"):
            if buf.startswith(tok):
                self._buf = buf[len(tok) :]
                return True
        if buf.startswith("assistant"):
            after = buf[len("assistant") :]
            if not after:
                if final:
                    self._buf = ""
                return False
            if after[0] in (" ", "\t", "\r", "\n"):
                self._buf = after.lstrip(" \t\r\n")
                return True
            if after.startswith("<"):
                self._buf = after
                return True
            # Plain text starting with "assistant..." (e.g. "assistants are great").
            self._state = "body"
            self._recipient = "user"
            return True

        m = HEADER_RE.match(buf)
        if m:
            self._recipient = m.group(1).strip()
            self._buf = buf[m.end() :]
            self._state = "body"
            return True

        if buf.startswith(ATEM_OPEN):
            self._return_recipient = "user"
            self._state = "atem"
            return True

        if buf.startswith("to="):
            if final:
                self._buf = ""
            return False

        if not final and _could_start_any(buf, HEADER_PREFIXES):
            return False

        if final and buf in ("<|start|>", "<|eom|>", "<|eot|>", "<|end_of_text|>"):
            self._buf = ""
            return False

        # Diverged from any ATEM header: treat as plain visible user text.
        self._state = "body"
        self._recipient = "user"
        return True

    def _step_body(self, events: list[tuple[str, Any]], *, final: bool) -> bool:
        buf = self._buf
        if not buf:
            return False

        if self._recipient == "self":
            idx, marker = _find_first_marker(buf, STOP_MARKERS)
            if idx != -1 and marker is not None:
                self._buf = buf[idx + len(marker) :]
                self._state = "header"
                self._recipient = ""
                return True
            if final:
                self._buf = ""
                return False
            cut = _safe_prefix_cut(buf, STOP_MARKERS)
            if cut > 0:
                self._buf = buf[cut:]
            return False

        if self._recipient in ("user", "commentary"):

            def visible(text: str) -> None:
                if self._recipient == "commentary":
                    events.append(("commentary", text))
                else:
                    events.append(("text", text))

            idx, marker = _find_first_marker(buf, BODY_USER_MARKERS)
            if idx != -1 and marker is not None:
                if idx > 0:
                    visible(buf[:idx])
                if marker == ATEM_OPEN:
                    self._buf = buf[idx:]
                    self._return_recipient = self._recipient
                    self._state = "atem"
                else:
                    self._buf = buf[idx + len(marker) :]
                    self._state = "header"
                    self._recipient = ""
                return True
            if final:
                visible(buf)
                self._buf = ""
                return False
            cut = _safe_prefix_cut(buf, BODY_USER_MARKERS)
            if cut > 0:
                visible(buf[:cut])
                self._buf = buf[cut:]
            return False

        # Tool recipient body: buffer until stop marker or closing ATEM block.
        idx, marker = _find_first_marker(buf, STOP_MARKERS)
        close_idx = buf.find(ATEM_CLOSE)
        if close_idx != -1 and (idx == -1 or close_idx < idx):
            end_pos = close_idx + len(ATEM_CLOSE)
            block = buf[:end_pos]
            for call in parse_atem_tool_calls(block, self.tool_schemas):
                events.append(("tool_call", call))
            self._buf = buf[end_pos:]
            return True
        if idx != -1 and marker is not None:
            block = buf[:idx]
            for call in parse_atem_tool_calls(block, self.tool_schemas):
                events.append(("tool_call", call))
            self._buf = buf[idx + len(marker) :]
            self._state = "header"
            self._recipient = ""
            return True
        if final:
            for call in parse_atem_tool_calls(buf, self.tool_schemas):
                events.append(("tool_call", call))
            self._buf = ""
            return False
        return False

    def _step_atem(self, events: list[tuple[str, Any]], *, final: bool) -> bool:
        buf = self._buf
        close_idx = buf.find(ATEM_CLOSE)
        stop_idx, marker = _find_first_marker(buf, STOP_MARKERS)
        if close_idx != -1 and (stop_idx == -1 or close_idx < stop_idx):
            end_pos = close_idx + len(ATEM_CLOSE)
            block = buf[:end_pos]
            for call in parse_atem_tool_calls(block, self.tool_schemas):
                events.append(("tool_call", call))
            self._buf = buf[end_pos:]
            self._state = "body"
            self._recipient = self._return_recipient
            return True
        if stop_idx != -1 and marker is not None:
            block = buf[:stop_idx]
            for call in parse_atem_tool_calls(block, self.tool_schemas):
                events.append(("tool_call", call))
            self._buf = buf[stop_idx + len(marker) :]
            self._state = "header"
            self._recipient = ""
            return True
        if final:
            for call in parse_atem_tool_calls(buf, self.tool_schemas):
                events.append(("tool_call", call))
            self._buf = ""
            return False
        return False


class TokenStreamDecoder:
    """Incrementally decodes token IDs without splitting multi-byte UTF-8 sequences."""

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._ids: list[int] = []

    def push(self, token_id: int) -> str:
        self._ids.append(token_id)
        decoded = self._tokenizer.decode(self._ids, skip_special_tokens=False)
        if decoded.endswith("\ufffd"):
            return ""
        self._ids.clear()
        return decoded

    def flush(self) -> str:
        if not self._ids:
            return ""
        decoded = self._tokenizer.decode(self._ids, skip_special_tokens=False)
        self._ids.clear()
        return decoded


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


class ResponseStore:
    """Bounded in-memory LRU store for OpenAI Responses API `previous_response_id`."""

    def __init__(self, max_entries: int = DEFAULT_MAX_RESPONSES) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = max_entries
        self._items: collections.OrderedDict[str, StoredResponse] = (
            collections.OrderedDict()
        )
        self._lock = threading.Lock()

    def put(self, record: StoredResponse) -> None:
        with self._lock:
            self._items[record.response_id] = record
            self._items.move_to_end(record.response_id)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)

    def get(self, response_id: str, workspace_id: str) -> StoredResponse | None:
        with self._lock:
            rec = self._items.get(response_id)
            if rec is None or rec.workspace_id != workspace_id:
                return None
            self._items.move_to_end(response_id)
            return rec

    def delete(self, response_id: str, workspace_id: str) -> bool:
        with self._lock:
            rec = self._items.get(response_id)
            if rec is None or rec.workspace_id != workspace_id:
                return False
            del self._items[response_id]
            return True

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


# ---------------------------------------------------------------------------
# Serial `muse-run --serve` subprocess backend and metrics
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class EngineConfig:
    binary: Path = Path("build-native-hip/muse-run")
    model: Path = Path(".local/glimmer-target.mi50")
    mode: str = "grouped"
    kv_mode: str = "q4"
    capacity: int = 8192
    chunk: int = 128
    max_tokens: int = 512
    temp: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    seed: int = 906
    kv_cache_ram_mib: int = DEFAULT_KV_CACHE_RAM_MIB
    kv_cache_vram_mib: int = DEFAULT_KV_CACHE_VRAM_MIB
    kv_cache_max_sessions: int = DEFAULT_KV_CACHE_MAX_SESSIONS
    kv_cache_min_tokens: int = 512
    kv_cache_block_tokens: int = 512
    kv_cache_checkpoint_tokens: int = 4096
    kv_cache_compression: str = "native"
    warmup: bool = False
    no_graph: bool = False
    adaptive_split_k: bool = False
    adapter: str | None = None
    adapter_strength: float | None = None
    assistant: Path | None = None
    draft_block: str = "adaptive"
    cancel_timeout_s: float = 10.0

    def build_command(self) -> list[str]:
        cmd = [
            str(self.binary),
            "--model",
            str(self.model),
            "--mode",
            self.mode,
            "--kv-mode",
            self.kv_mode,
            "--capacity",
            str(self.capacity),
            "--chunk",
            str(self.chunk),
            "--max-tokens",
            str(self.max_tokens),
            "--kv-cache-ram-mib",
            str(self.kv_cache_ram_mib),
            "--kv-cache-vram-mib",
            str(self.kv_cache_vram_mib),
            "--kv-cache-max-sessions",
            str(self.kv_cache_max_sessions),
            "--kv-cache-min-tokens",
            str(self.kv_cache_min_tokens),
            "--kv-cache-block-tokens",
            str(self.kv_cache_block_tokens),
            "--kv-cache-checkpoint-tokens",
            str(self.kv_cache_checkpoint_tokens),
            "--kv-cache-compression",
            self.kv_cache_compression,
            "--serve",
        ]
        if self.warmup:
            cmd.append("--warmup")
        if self.no_graph:
            cmd.append("--no-graph")
        if self.adaptive_split_k:
            cmd.append("--adaptive-split-k")
        if self.adapter is not None:
            cmd.extend(["--adapter", self.adapter])
        if self.adapter_strength is not None:
            cmd.extend(["--adapter-strength", str(self.adapter_strength)])
        if self.assistant is not None:
            cmd.extend(["--assistant", str(self.assistant)])
            cmd.extend(["--draft-block", str(self.draft_block)])
        return cmd


@dataclasses.dataclass
class MetricsSnapshot:
    started_at: float = dataclasses.field(default_factory=time.time)
    requests_total: int = 0
    requests_succeeded: int = 0
    requests_failed: int = 0
    requests_cancelled: int = 0
    prompt_tokens_total: int = 0
    prefill_tokens_run_total: int = 0
    generated_tokens_total: int = 0
    prefill_cache_hit_tokens_total: int = 0
    subprocess_restarts_total: int = 0
    last_ttft_ms: float = 0.0
    last_prefill_tok_s: float = 0.0
    last_decode_tok_s: float = 0.0
    last_decode_p50_ms: float = 0.0
    last_decode_p95_ms: float = 0.0
    last_peak_vram_mib: int = 0
    last_total_vram_mib: int = 0
    last_cache_bytes: int = 0
    last_vram_cache_bytes: int = 0
    last_vram_hits: int = 0
    last_ram_hits: int = 0
    last_vram_demotions: int = 0
    last_evictions: int = 0
    last_save_ms: float = 0.0
    last_restore_ms: float = 0.0


@dataclasses.dataclass
class GenerationResult:
    request_id: str
    out_ids: list[int]
    stats: dict[str, Any]
    cancelled: bool = False


class MuseServeBackend:
    """Manages a single serial `muse-run --serve` subprocess with JSONL streaming."""

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.metrics = MetricsSnapshot()
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=100)
        self._stderr_thread: threading.Thread | None = None
        self._lock = asyncio.Lock()
        self._proc_lock = threading.Lock()
        self._active_request_id: str | None = None
        self._active_workspace_id: str | None = None
        self._cancel_sent_for: str | None = None
        self._queued_requests = 0
        self.tokenizer_ms = 0.0
        self.queue_ms = 0.0
        self.suffix_ms = 0.0
        self._active_runner: asyncio.Task[None] | None = None

    def start(self) -> None:
        with self._proc_lock:
            if self._proc is not None and self._proc.poll() is None:
                return
            is_restart = self._proc is not None
            if self._proc is not None:
                self._close_pipes(self._proc)
            env = os.environ.copy()
            env.pop("HSA_OVERRIDE_GFX_VERSION", None)
            env.pop("MUSE_API_KEYS", None)
            cmd = self.config.build_command()
            self._stderr_tail.clear()
            self._proc = subprocess.Popen(
                cmd,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
            if is_restart:
                self.metrics.subprocess_restarts_total += 1
            proc = self._proc
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr,
                args=(proc,),
                daemon=True,
                name="muse-run-stderr",
            )
            self._stderr_thread.start()

    def _drain_stderr(self, proc: subprocess.Popen[str]) -> None:
        if proc.stderr is None:
            return
        for line in proc.stderr:
            self._stderr_tail.append(line.rstrip("\n"))

    def is_alive(self) -> bool:
        with self._proc_lock:
            return self._proc is not None and self._proc.poll() is None

    def stop(self) -> None:
        with self._proc_lock:
            proc = self._proc
            self._proc = None
        if proc is None:
            return
        if proc.poll() is None:
            if self._active_request_id is not None:
                self._send_sigusr1(proc)
            try:
                if proc.stdin and not proc.stdin.closed:
                    proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)

        self._close_pipes(proc)

    def _close_pipes(self, proc: subprocess.Popen[str]) -> None:
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=1)
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                with contextlib.suppress(OSError):
                    pipe.close()

    def _send_sigusr1(self, proc: subprocess.Popen[str]) -> bool:
        sig = getattr(signal, "SIGUSR1", None)
        if sig is None or proc.poll() is not None:
            return False
        try:
            proc.send_signal(sig)
            return True
        except (ProcessLookupError, OSError):
            return False

    def cancel_request(self, request_id: str, workspace_id: str | None = None) -> bool:
        """Send SIGUSR1 to cancel the currently active request."""
        if self._active_request_id != request_id:
            return False
        if workspace_id is not None and self._active_workspace_id != workspace_id:
            return False
        if self._cancel_sent_for == request_id:
            return True
        with self._proc_lock:
            proc = self._proc
        if proc is None:
            return False
        sent = self._send_sigusr1(proc)
        if sent:
            self._cancel_sent_for = request_id
        return sent

    def _record_final_stats(self, stats: dict[str, Any], prompt_fallback: int) -> None:
        m = self.metrics
        prompt_toks = int(stats.get("prompt_tokens", prompt_fallback))
        prefill_run = int(stats.get("prefill_tokens_run", prompt_toks))
        out_ids = stats.get("out_ids")
        gen_toks = int(
            stats.get(
                "generated_tokens", len(out_ids) if isinstance(out_ids, list) else 0
            )
        )
        m.prompt_tokens_total += prompt_toks
        m.prefill_tokens_run_total += prefill_run
        m.generated_tokens_total += gen_toks
        m.prefill_cache_hit_tokens_total += max(0, prompt_toks - prefill_run)
        if "ttft_ms" in stats:
            m.last_ttft_ms = float(stats["ttft_ms"])
        if "prefill_tok_s" in stats:
            m.last_prefill_tok_s = float(stats["prefill_tok_s"])
        if "decode_tok_s" in stats:
            m.last_decode_tok_s = float(stats["decode_tok_s"])
        if "decode_p50_ms" in stats:
            m.last_decode_p50_ms = float(stats["decode_p50_ms"])
        if "decode_p95_ms" in stats:
            m.last_decode_p95_ms = float(stats["decode_p95_ms"])
        if "peak_vram_mib" in stats:
            m.last_peak_vram_mib = int(stats["peak_vram_mib"])
        if "total_vram_mib" in stats:
            m.last_total_vram_mib = int(stats["total_vram_mib"])
        if "cache_bytes" in stats:
            m.last_cache_bytes = int(stats["cache_bytes"])
        if "vram_cache_bytes" in stats:
            m.last_vram_cache_bytes = int(stats["vram_cache_bytes"])
        if "vram_hits" in stats:
            m.last_vram_hits = int(stats["vram_hits"])
        if "ram_hits" in stats:
            m.last_ram_hits = int(stats["ram_hits"])
        if "vram_demotions" in stats:
            m.last_vram_demotions = int(stats["vram_demotions"])
        if "evictions" in stats:
            m.last_evictions = int(stats["evictions"])
        if "save_ms" in stats:
            m.last_save_ms = float(stats["save_ms"])
        if "restore_ms" in stats:
            m.last_restore_ms = float(stats["restore_ms"])

    def _force_kill_unlocked(self) -> None:
        with self._proc_lock:
            proc = self._proc
            self._proc = None
        if proc is not None and proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass

        if proc is not None and proc.poll() is not None:
            self._close_pipes(proc)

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
        is_disconnected: Callable[[], asyncio.Future[bool]] | None = None,
    ) -> AsyncIterator[tuple[str, Any]]:
        """Yield `("token", int)` lines in real time, then `("final", GenerationResult)`."""
        validate_safe_id(request_id, "request_id")
        validate_safe_id(session_id, "session_id")
        validate_safe_id(workspace_id, "workspace_id")
        if not ids:
            raise ValidationError("prompt ids cannot be empty")
        if max_tokens < 1:
            raise ValidationError("max_tokens must be >= 1")
        if len(ids) >= self.config.capacity:
            raise ValidationError(
                f"prompt length ({len(ids)}) exceeds context capacity ({self.config.capacity})"
            )
        max_allowed = self.config.capacity - len(ids)
        max_tokens = min(max_tokens, max_allowed)

        payload = {
            "ids": ids,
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

        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue[tuple[str, Any] | None] = asyncio.Queue()
        client_cancelled = threading.Event()
        queued_at = time.perf_counter()
        self.metrics.requests_total += 1
        self._queued_requests += 1

        async def _runner() -> None:
            acquired = False
            try:
                await self._lock.acquire()
                acquired = True
                self._active_runner = asyncio.current_task()
                queue_ms = (time.perf_counter() - queued_at) * 1000
                self._queued_requests -= 1
                if client_cancelled.is_set():
                    self.metrics.requests_cancelled += 1
                    return

                self.start()
                with self._proc_lock:
                    proc = self._proc
                if proc is None or proc.stdin is None or proc.stdout is None:
                    raise BackendError("muse-run --serve failed to start")

                self._active_request_id = request_id
                self._active_workspace_id = workspace_id
                self._cancel_sent_for = None

                line_bytes = json.dumps(payload, separators=(",", ":")) + "\n"
                try:

                    def write_request():
                        proc.stdin.write(line_bytes)
                        proc.stdin.flush()

                    await asyncio.to_thread(write_request)
                except OSError as exc:
                    self._force_kill_unlocked()
                    raise BackendError(
                        f"failed writing to muse-run --serve: {exc}"
                    ) from exc

                raw_q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

                def _reader() -> None:
                    assert proc.stdout is not None
                    try:
                        while True:
                            line = proc.stdout.readline()
                            if not line:
                                loop.call_soon_threadsafe(
                                    raw_q.put_nowait, ("eof", None)
                                )
                                return
                            stripped = line.strip()
                            if not stripped.startswith("{"):
                                if stripped:
                                    logger.debug("muse-run stdout: %s", stripped)
                                continue
                            try:
                                obj = json.loads(stripped)
                            except json.JSONDecodeError as exc:
                                loop.call_soon_threadsafe(
                                    raw_q.put_nowait,
                                    ("error", f"malformed JSON from muse-run: {exc}"),
                                )
                                return
                            loop.call_soon_threadsafe(raw_q.put_nowait, ("json", obj))
                            if "out_ids" in obj or "error" in obj:
                                return
                    except (OSError, ValueError, TypeError) as exc:
                        loop.call_soon_threadsafe(raw_q.put_nowait, ("error", str(exc)))

                reader = threading.Thread(
                    target=_reader, daemon=True, name=f"muse-read-{request_id[:12]}"
                )
                reader.start()

                cancel_deadline: float | None = None
                while True:
                    if (
                        client_cancelled.is_set() or self._cancel_sent_for == request_id
                    ) and cancel_deadline is None:
                        self.cancel_request(request_id, workspace_id)
                        cancel_deadline = (
                            time.monotonic() + self.config.cancel_timeout_s
                        )

                    timeout: float | None = None
                    if cancel_deadline is not None:
                        timeout = max(0.0, cancel_deadline - time.monotonic())

                    try:
                        if timeout is None:
                            kind, val = await asyncio.wait_for(
                                raw_q.get(), timeout=0.25
                            )
                        else:
                            kind, val = await asyncio.wait_for(
                                raw_q.get(), timeout=timeout
                            )
                    except TimeoutError:
                        if timeout is None:
                            continue
                        self._force_kill_unlocked()
                        self.metrics.requests_cancelled += 1
                        out_q.put_nowait(
                            (
                                "error",
                                BackendError("timed out cancelling muse-run --serve"),
                            )
                        )
                        return

                    if kind == "eof":
                        err_tail = "\n".join(self._stderr_tail)
                        self._force_kill_unlocked()
                        msg = "muse-run --serve exited unexpectedly"
                        if err_tail:
                            logger.error("%s: %s", msg, err_tail)
                        raise BackendError(msg)
                    if kind == "error":
                        self._force_kill_unlocked()
                        raise BackendError(str(val))

                    obj = val
                    obj_req_id = obj.get("request_id")
                    if "error" in obj:
                        if (
                            client_cancelled.is_set()
                            or self._cancel_sent_for == request_id
                        ):
                            self.metrics.requests_cancelled += 1
                            out_q.put_nowait(
                                (
                                    "final",
                                    GenerationResult(
                                        request_id=request_id,
                                        out_ids=[],
                                        stats=obj,
                                        cancelled=True,
                                    ),
                                )
                            )
                            return
                        raise BackendError(str(obj["error"]))

                    if "out_ids" in obj:
                        if obj_req_id is not None and obj_req_id != request_id:
                            raise BackendError(
                                f"mismatched final request_id: expected {request_id}, got {obj_req_id}"
                            )
                        self.queue_ms = queue_ms
                        self.suffix_ms = obj.get("suffix_ms", 0.0)
                        self._record_final_stats(obj, prompt_fallback=len(ids))
                        was_cancelled = (
                            client_cancelled.is_set()
                            or self._cancel_sent_for == request_id
                        )
                        if was_cancelled:
                            self.metrics.requests_cancelled += 1
                        else:
                            self.metrics.requests_succeeded += 1
                        out_q.put_nowait(
                            (
                                "final",
                                GenerationResult(
                                    request_id=request_id,
                                    out_ids=[int(x) for x in obj["out_ids"]],
                                    stats=obj,
                                    cancelled=was_cancelled,
                                ),
                            )
                        )
                        return

                    if "token" in obj:
                        if obj_req_id is not None and obj_req_id != request_id:
                            raise BackendError(
                                f"mismatched token request_id: expected {request_id}, got {obj_req_id}"
                            )
                        if not client_cancelled.is_set():
                            out_q.put_nowait(("token", int(obj["token"])))
            except BackendError as exc:
                self.metrics.requests_failed += 1
                out_q.put_nowait(("error", exc))
            except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
                self.metrics.requests_failed += 1
                out_q.put_nowait(("error", BackendError(str(exc))))
            finally:
                if not acquired:
                    self._queued_requests = max(0, self._queued_requests - 1)
                else:
                    self._active_request_id = None
                    self._active_workspace_id = None
                    self._cancel_sent_for = None
                    self._active_runner = None
                    self._lock.release()
                out_q.put_nowait(None)

        runner_task = asyncio.create_task(_runner())
        try:
            while True:
                try:
                    item = await asyncio.wait_for(out_q.get(), timeout=0.2)
                except TimeoutError:
                    if is_disconnected and await is_disconnected():
                        client_cancelled.set()
                        if self._active_runner is runner_task:
                            self.cancel_request(request_id, workspace_id)
                        return
                    continue
                if item is None:
                    break
                kind, val = item
                if kind == "error":
                    raise val
                yield kind, val
        except (asyncio.CancelledError, GeneratorExit):
            client_cancelled.set()
            if self._active_runner is runner_task:
                self.cancel_request(request_id, workspace_id)
            raise
        finally:
            if not runner_task.done() and client_cancelled.is_set():
                # Keep draining safely inside runner_task so the lock is held until EOF/final JSON.
                pass
            elif not runner_task.done():
                client_cancelled.set()
                if self._active_runner is runner_task:
                    self.cancel_request(request_id, workspace_id)

    def health(self, responses_in_ram: int) -> dict[str, Any]:
        alive = self.is_alive()
        with self._proc_lock:
            pid = (
                self._proc.pid
                if (self._proc is not None and self._proc.poll() is None)
                else None
            )
        return {
            "status": "ok" if alive else "degraded",
            "engine": {
                "alive": alive,
                "pid": pid,
                "busy": self._active_request_id is not None,
                "queued_requests": self._queued_requests,
                "mode": self.config.mode,
                "kv_mode": self.config.kv_mode,
                "kv_cache_ram_mib": self.config.kv_cache_ram_mib,
                "kv_cache_vram_mib": self.config.kv_cache_vram_mib,
                "kv_cache_max_sessions": self.config.kv_cache_max_sessions,
                "restarts": self.metrics.subprocess_restarts_total,
            },
            "responses_in_ram": responses_in_ram,
            "uptime_s": round(time.time() - self.metrics.started_at, 3),
        }

    def metrics_dict(self, responses_in_ram: int) -> dict[str, Any]:
        m = self.metrics
        return {
            "alive": 1 if self.is_alive() else 0,
            "active_requests": 1 if self._active_request_id is not None else 0,
            "queued_requests": self._queued_requests,
            "requests_total": m.requests_total,
            "requests_succeeded": m.requests_succeeded,
            "requests_failed": m.requests_failed,
            "requests_cancelled": m.requests_cancelled,
            "prompt_tokens_total": m.prompt_tokens_total,
            "prefill_tokens_run_total": m.prefill_tokens_run_total,
            "prefill_cache_hit_tokens_total": m.prefill_cache_hit_tokens_total,
            "generated_tokens_total": m.generated_tokens_total,
            "subprocess_restarts_total": m.subprocess_restarts_total,
            "ttft_ms": m.last_ttft_ms,
            "prefill_tok_s": m.last_prefill_tok_s,
            "decode_tok_s": m.last_decode_tok_s,
            "decode_p50_ms": m.last_decode_p50_ms,
            "decode_p95_ms": m.last_decode_p95_ms,
            "peak_vram_mib": m.last_peak_vram_mib,
            "total_vram_mib": m.last_total_vram_mib,
            "cache_bytes": m.last_cache_bytes,
            "vram_cache_bytes": m.last_vram_cache_bytes,
            "vram_hits": m.last_vram_hits,
            "ram_hits": m.last_ram_hits,
            "vram_demotions": m.last_vram_demotions,
            "tokenizer_ms": self.tokenizer_ms,
            "queue_ms": self.queue_ms,
            "suffix_ms": self.suffix_ms,
            "evictions": m.last_evictions,
            "save_ms": m.last_save_ms,
            "restore_ms": m.last_restore_ms,
            "kv_cache_ram_mib": self.config.kv_cache_ram_mib,
            "kv_cache_vram_mib": self.config.kv_cache_vram_mib,
            "kv_cache_max_sessions": self.config.kv_cache_max_sessions,
            "responses_in_ram": responses_in_ram,
        }

    def metrics_prometheus(self, responses_in_ram: int) -> str:
        d = self.metrics_dict(responses_in_ram)
        lines = [
            f"muse_engine_alive {d['alive']}",
            f"muse_active_requests {d['active_requests']}",
            f"muse_queued_requests {d['queued_requests']}",
            f"muse_requests_total {d['requests_total']}",
            f"muse_requests_succeeded_total {d['requests_succeeded']}",
            f"muse_requests_failed_total {d['requests_failed']}",
            f"muse_requests_cancelled_total {d['requests_cancelled']}",
            f"muse_prompt_tokens_total {d['prompt_tokens_total']}",
            f"muse_prefill_tokens_run_total {d['prefill_tokens_run_total']}",
            f"muse_prefill_cache_hit_tokens_total {d['prefill_cache_hit_tokens_total']}",
            f"muse_generated_tokens_total {d['generated_tokens_total']}",
            f"muse_subprocess_restarts_total {d['subprocess_restarts_total']}",
            f"muse_ttft_ms {d['ttft_ms']}",
            f"muse_prefill_tok_s {d['prefill_tok_s']}",
            f"muse_decode_tok_s {d['decode_tok_s']}",
            f"muse_decode_p50_ms {d['decode_p50_ms']}",
            f"muse_decode_p95_ms {d['decode_p95_ms']}",
            f"muse_peak_vram_mib {d['peak_vram_mib']}",
            f"muse_total_vram_mib {d['total_vram_mib']}",
            f"muse_queue_ms {self.queue_ms}",
            f"muse_tokenizer_ms {self.tokenizer_ms}",
            f"muse_suffix_ms {self.suffix_ms}",
            f"muse_kv_cache_bytes {d['cache_bytes']}",
            f"muse_kv_cache_vram_bytes {d['vram_cache_bytes']}",
            f"muse_kv_cache_vram_hits {d['vram_hits']}",
            f"muse_kv_cache_ram_hits {d['ram_hits']}",
            f"muse_kv_cache_vram_demotions {d['vram_demotions']}",
            f"muse_kv_cache_evictions {d['evictions']}",
            f"muse_kv_cache_save_ms {d['save_ms']}",
            f"muse_kv_cache_restore_ms {d['restore_ms']}",
            f"muse_kv_cache_ram_mib {d['kv_cache_ram_mib']}",
            f"muse_kv_cache_vram_mib {d['kv_cache_vram_mib']}",
            f"muse_kv_cache_max_sessions {d['kv_cache_max_sessions']}",
            f"muse_responses_in_ram {d['responses_in_ram']}",
        ]
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    response_format: dict[str, Any] | None = None
    reasoning_effort: str | None = None
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0.0)
    top_k: int | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    seed: int | None = Field(default=None, ge=0, le=2**64 - 1)
    session_id: str | None = None
    prompt_cache_key: str | None = None


class ResponsesRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    input: str | list[dict[str, Any]]
    instructions: str | None = None
    previous_response_id: str | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    text: dict[str, Any] | None = None
    reasoning: dict[str, Any] | None = None
    reasoning_effort: str | None = None
    stream: bool = False
    store: bool = True
    max_output_tokens: int | None = Field(default=None, ge=1)
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0.0)
    top_k: int | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    seed: int | None = Field(default=None, ge=0, le=2**64 - 1)
    session_id: str | None = None
    prompt_cache_key: str | None = None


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
    raw = (
        body_session_id
        or request.headers.get("x-session-id")
        or prompt_cache_key
        or fallback
    )
    if raw:
        return validate_safe_id(raw.strip(), "session_id")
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


def create_app(
    *,
    backend: MuseServeBackend,
    tokenizer: Any,
    chat_template: MetaAtemTemplate | None = None,
    auth: ApiKeyAuth | None = None,
    response_store: ResponseStore | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    lazy_start: bool = False,
) -> FastAPI:
    bos_token, stop_ids = _resolve_bos_and_stops(tokenizer)
    template = chat_template or MetaAtemTemplate(bos_token=bos_token)
    key_auth = auth or ApiKeyAuth(allow_anonymous=False)
    store = response_store if response_store is not None else ResponseStore()

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        if not lazy_start:
            backend.start()
        try:
            yield
        finally:
            backend.stop()

    app = FastAPI(title="MI-Kernel Muse Gateway", lifespan=lifespan)
    app.state.backend = backend
    app.state.response_store = store
    app.state.auth = key_auth

    @app.exception_handler(ValidationError)
    async def _handle_validation(_req: Request, exc: ValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"error": {"message": str(exc), "type": "invalid_request_error"}},
        )

    @app.exception_handler(BackendError)
    async def _handle_backend(_req: Request, exc: BackendError) -> JSONResponse:
        return JSONResponse(
            status_code=502,
            content={"error": {"message": str(exc), "type": "server_error"}},
        )

    def details(result):
        stats = result.stats if result else {}
        return {
            "cached_tokens": stats.get(
                "cached_tokens",
                max(
                    0,
                    stats.get("prompt_tokens", 0) - stats.get("prefill_tokens_run", 0),
                ),
            )
        }

    def _encode_prompt(rendered: str) -> list[int]:
        enc = tokenizer.encode(rendered, add_special_tokens=False)
        ids = list(enc.ids)
        if not ids or len(ids) >= backend.config.capacity:
            raise ValidationError("empty prompt or context overflow")
        return ids

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return backend.health(len(store))

    @app.get("/metrics")
    async def metrics(request: Request, format: str | None = None) -> Response:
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

    @app.post("/v1/requests/{request_id}/cancel")
    async def cancel_active_request(
        request_id: str, request: Request
    ) -> dict[str, Any]:
        workspace_id = key_auth.authenticate(request.headers)
        safe_req_id = validate_safe_id(request_id, "request_id")
        cancelled = backend.cancel_request(safe_req_id, workspace_id=workspace_id)
        if not cancelled:
            raise HTTPException(
                status_code=404,
                detail={
                    "error": {
                        "message": "active request not found",
                        "type": "not_found",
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
                    "error": {"message": "response not found", "type": "not_found"}
                },
            )
        return rec.response_obj

    @app.delete("/v1/responses/{response_id}")
    async def delete_response(response_id: str, request: Request) -> dict[str, Any]:
        workspace_id = key_auth.authenticate(request.headers)
        safe_id = validate_safe_id(response_id, "response_id")
        if not store.delete(safe_id, workspace_id):
            raise HTTPException(
                status_code=404,
                detail={
                    "error": {"message": "response not found", "type": "not_found"}
                },
            )
        return {"id": safe_id, "object": "response", "deleted": True}

    @app.post("/v1/chat/completions")
    async def chat_completions(
        body: ChatCompletionRequest, request: Request
    ) -> Response:
        workspace_id = key_auth.authenticate(request.headers)
        request_id = _resolve_request_id(request)
        if getattr(body, "modalities", None) not in (None, ["text"]):
            raise ValidationError("only text output is supported")
        if body.tool_choice == "none":
            body.tools = None
        elif body.tool_choice not in (None, "auto"):
            raise ValidationError("only auto and none tool_choice are supported")
        session_id = _resolve_session_id(
            request, body.session_id, body.prompt_cache_key
        )
        reasoning_effort = body.reasoning_effort or "xhigh"
        rendered = template.render(
            body.messages,
            tools=body.tools,
            response_format=body.response_format,
            reasoning_effort=reasoning_effort,
            add_generation_prompt=True,
        )
        started = time.perf_counter()
        prompt_ids = await asyncio.to_thread(_encode_prompt, rendered)
        backend.tokenizer_ms = (time.perf_counter() - started) * 1000
        tool_schemas = extract_tool_schemas(body.tools)

        max_tokens = (
            body.max_completion_tokens or body.max_tokens or backend.config.max_tokens
        )
        temp = backend.config.temp if body.temperature is None else body.temperature
        top_k = backend.config.top_k if body.top_k is None else body.top_k
        top_p = backend.config.top_p if body.top_p is None else body.top_p
        seed = backend.config.seed if body.seed is None else body.seed
        resp_model = body.model or model_name
        completion_id = new_safe_id("chatcmpl")
        created = int(time.time())
        headers = {"X-Request-Id": request_id}

        max_tokens = min(max_tokens, backend.config.capacity - len(prompt_ids))
        base = {"id": completion_id, "created": created, "model": resp_model}

        async def chunks():
            decoder = TokenStreamDecoder(tokenizer)
            parser = AtemStreamParser(tool_schemas)
            yield {"role": "assistant", "content": ""}, None, None
            calls = 0
            async for kind, val in backend.stream_generate(
                ids=prompt_ids,
                max_tokens=max_tokens,
                temp=temp,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
                request_id=request_id,
                session_id=session_id,
                workspace_id=workspace_id,
                is_disconnected=request.is_disconnected,
            ):
                parts = (
                    parser.feed(decoder.push(val))
                    if kind == "token"
                    else parser.feed(decoder.flush()) + parser.finish()
                )
                for channel, value in parts:
                    if channel == "tool_call":
                        call = {
                            "index": calls,
                            "id": value.id,
                            "type": "function",
                            "function": {
                                "name": value.name,
                                "arguments": value.arguments,
                            },
                        }
                        yield {"tool_calls": [call]}, None, None
                        calls += 1
                    else:
                        yield (
                            {"content" if channel == "text" else "commentary": value},
                            None,
                            None,
                        )
                if kind == "final":
                    n = val.stats.get("generated_tokens", len(val.out_ids))
                    usage = {
                        "prompt_tokens": len(prompt_ids),
                        "prompt_tokens_details": details(val),
                        "completion_tokens": n,
                        "total_tokens": len(prompt_ids) + n,
                    }
                    yield (
                        {},
                        _infer_finish_reason(
                            val.out_ids, max_tokens, bool(calls), stop_ids
                        ),
                        usage,
                    )

        if not body.stream:
            message = {"role": "assistant"}
            parts = {"content": [], "commentary": []}
            async for delta, finish, usage in chunks():
                for key, values in parts.items():
                    if key in delta:
                        values.append(delta[key])
                for call in delta.get("tool_calls", []):
                    call.pop("index")
                    message.setdefault("tool_calls", []).append(call)
                if finish:
                    message["content"] = "".join(parts["content"]) or (
                        None if "tool_calls" in message else ""
                    )
                    if parts["commentary"]:
                        message["commentary"] = "".join(parts["commentary"])
                    choice = {"index": 0, "message": message, "finish_reason": finish}
                    return JSONResponse(
                        headers=headers,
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
                async for delta, finish, usage in chunks():
                    choice = {"index": 0, "delta": delta, "finish_reason": finish}
                    yield _sse_data({**chunk, "choices": [choice]})
                    if usage and (body.stream_options or {}).get("include_usage"):
                        yield _sse_data({**chunk, "choices": [], "usage": usage})
            except BackendError as exc:
                yield _sse_data(
                    {"error": {"message": str(exc), "type": "server_error"}}
                )
            yield _sse_data("[DONE]")

        return StreamingResponse(
            _sse_gen(),
            media_type="text/event-stream",
            headers={
                **headers,
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/v1/responses")
    async def responses_endpoint(body: ResponsesRequest, request: Request) -> Response:
        workspace_id = key_auth.authenticate(request.headers)
        request_id = _resolve_request_id(request)
        if getattr(body, "modalities", None) not in (None, ["text"]):
            raise ValidationError("only text output is supported")
        if body.tool_choice == "none":
            body.tools = None
        elif body.tool_choice not in (None, "auto"):
            raise ValidationError("only auto and none tool_choice are supported")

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
                            "type": "not_found",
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
        response_format: dict[str, Any] | None = None
        if isinstance(body.text, dict) and isinstance(body.text.get("format"), dict):
            fmt = body.text["format"]
            if fmt.get("type") == "json_schema" and isinstance(fmt.get("schema"), dict):
                response_format = {
                    "type": "json_schema",
                    "json_schema": {"schema": fmt["schema"]},
                }

        reasoning_effort = body.reasoning_effort
        if not reasoning_effort and isinstance(body.reasoning, dict):
            eff = body.reasoning.get("effort")
            if isinstance(eff, str):
                reasoning_effort = eff
        reasoning_effort = reasoning_effort or "xhigh"

        rendered = template.render(
            messages,
            tools=body.tools,
            response_format=response_format,
            reasoning_effort=reasoning_effort,
            add_generation_prompt=True,
        )
        started = time.perf_counter()
        prompt_ids = await asyncio.to_thread(_encode_prompt, rendered)
        backend.tokenizer_ms = (time.perf_counter() - started) * 1000
        tool_schemas = extract_tool_schemas(body.tools)

        max_tokens = (
            body.max_output_tokens or body.max_tokens or backend.config.max_tokens
        )
        temp = backend.config.temp if body.temperature is None else body.temperature
        top_k = backend.config.top_k if body.top_k is None else body.top_k
        top_p = backend.config.top_p if body.top_p is None else body.top_p
        seed = backend.config.seed if body.seed is None else body.seed
        resp_model = body.model or model_name
        response_id = new_safe_id("resp")
        created_at = int(time.time())
        headers = {"X-Request-Id": request_id}

        max_tokens = min(max_tokens, backend.config.capacity - len(prompt_ids))

        async def events():
            decoder = TokenStreamDecoder(tokenizer)
            parser = AtemStreamParser(tool_schemas)
            output = []
            history = []
            answer = []
            current = None
            result = None

            def response(status):
                stats = result.stats if result else {}
                count = stats.get("generated_tokens", 0)
                return {
                    "id": response_id,
                    "object": "response",
                    "created_at": created_at,
                    "status": status,
                    "model": resp_model,
                    "previous_response_id": body.previous_response_id,
                    "output": output.copy(),
                    "output_text": "".join(answer),
                    "incomplete_details": {"reason": "max_output_tokens"}
                    if status == "incomplete"
                    else None,
                    "usage": {
                        "input_tokens": len(prompt_ids),
                        "input_tokens_details": details(result),
                        "output_tokens": count,
                        "total_tokens": len(prompt_ids) + count,
                    },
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
                yield dict(type="response.output_text.done", text=text, **fields)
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
                    }

            yield {"type": "response.created", "response": response("in_progress")}
            async for kind, val in backend.stream_generate(
                ids=prompt_ids,
                max_tokens=max_tokens,
                temp=temp,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
                request_id=request_id,
                session_id=session_id,
                workspace_id=workspace_id,
                is_disconnected=request.is_disconnected,
            ):
                if kind == "token":
                    for ev in consume(parser.feed(decoder.push(val))):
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
                _infer_finish_reason(result.out_ids, max_tokens, False, stop_ids)
                == "length"
            ):
                status = "incomplete"
            obj = response(status)
            if body.store and status == "completed":
                store.put(
                    StoredResponse(
                        response_id,
                        workspace_id,
                        session_id,
                        messages + history,
                        obj,
                        time.time(),
                    )
                )
            yield {
                "type": "response."
                + ("completed" if status == "completed" else "incomplete"),
                "response": obj,
            }

        if not body.stream:
            async for ev in events():
                if ev["type"] in ("response.completed", "response.incomplete"):
                    return JSONResponse(content=ev["response"], headers=headers)
            raise BackendError("generation interrupted")

        async def _resp_sse():
            seq = 0
            try:
                async for ev in events():
                    yield _sse_event(ev["type"], dict(ev, sequence_number=seq))
                    seq += 1
            except BackendError as exc:
                yield _sse_event(
                    "response.failed",
                    {
                        "type": "response.failed",
                        "sequence_number": seq,
                        "response": {
                            "id": response_id,
                            "object": "response",
                            "status": "failed",
                            "error": {"message": str(exc), "type": "server_error"},
                        },
                    },
                )

        return StreamingResponse(
            _resp_sse(),
            media_type="text/event-stream",
            headers={
                **headers,
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app


def make_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--binary", type=Path, default=Path("build-native-hip/muse-run")
    )
    parser.add_argument(
        "--model", type=Path, default=Path(".local/glimmer-target.mi50")
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument(
        "--tokenizer", type=Path, default=Path(".local/target/tokenizer.json")
    )
    parser.add_argument(
        "--chat-template", type=Path, default=Path(".local/target/chat_template.jinja")
    )
    parser.add_argument("--mode", choices=("grouped",), default="grouped")
    parser.add_argument("--kv-mode", choices=("fp16", "q4"), default="q4")
    parser.add_argument("--capacity", type=int, default=8192)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temp", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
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
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--adapter-strength", type=float, default=None)
    parser.add_argument("--assistant", type=Path, default=None)
    parser.add_argument(
        "--draft-block",
        choices=("adaptive", "16", "8", "4"),
        default="adaptive",
    )
    parser.add_argument("--cancel-timeout", type=float, default=10.0)
    parser.add_argument("--lazy-start", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    args = make_arg_parser().parse_args(argv)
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
        (args.tokenizer, "tokenizer.json"),
        (args.chat_template, "chat_template.jinja"),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[name]["sha256"]:
            raise ValueError(f"unexpected Meta artifact {path}")
    tokenizer = load_tokenizer(args.tokenizer)
    bos_token, _ = _resolve_bos_and_stops(tokenizer)
    template = MetaAtemTemplate(
        args.chat_template,
        bos_token=bos_token,
    )
    config = EngineConfig(
        binary=args.binary,
        model=args.model,
        mode=args.mode,
        kv_mode=args.kv_mode,
        capacity=args.capacity,
        chunk=args.chunk,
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
        adapter=args.adapter,
        adapter_strength=args.adapter_strength,
        assistant=args.assistant,
        draft_block=args.draft_block,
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
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
