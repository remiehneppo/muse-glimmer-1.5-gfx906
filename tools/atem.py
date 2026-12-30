"""Meta ATEM chat template rendering, tool schemas, stream parser, stop filter, and shared errors.

This module intentionally has zero FastAPI/Pydantic imports and loads Jinja2 lazily inside
`MetaAtemTemplate.__init__` so pure-Python parsing and validation work without optional deps.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import html
import json
import math
import re
import uuid
from pathlib import Path
from typing import Any

from .model_dir import model_dir

DEFAULT_BOS_TOKEN = "<|begin_of_text|>"
DEFAULT_BOS_ID = 200000
DEFAULT_EOS_ID = 200001
DEFAULT_EOT_ID = 200008

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
GENERATION_TAG_RE = re.compile(r"\{%-?\s*(?:end)?generation\s*-?%\}")
HEADER_RE = re.compile(r"^to=([^<\r\n]+?)<\|message\|>")

STOP_MARKERS: tuple[str, ...] = (
    "<|eom|>",
    "<|eot|>",
    "<|end_of_text|>",
    "<|start|>",
)
ATEM_OPEN = "<atem:function_calls>"
ATEM_CLOSE = "</atem:function_calls>"
_CLOSE_PARAM = "</" + "atem:parameter>"
_CLOSE_INVOKE = "</" + "atem:invoke>"
# Lookahead-safe regexes: only accept a closing tag when followed by
# another invoke/parameter tag, ATEM_CLOSE, or end-of-text, so literal
# closing tags inside parameter values are not prematurely truncated.
_INVOKE_RE = re.compile(
    r'<atem:invoke\s+name="([^"]+)"\s*>(.*?)'
    + _CLOSE_INVOKE + r'(?=\s*(?:<atem:invoke\b|' + re.escape(ATEM_CLOSE) + r'|\Z))',
    re.DOTALL,
)
_PARAM_RE = re.compile(
    r'<atem:parameter\s+name="([^"]+)"\s*>(.*?)'
    + _CLOSE_PARAM + r'(?=\s*(?:<atem:parameter\b|' + re.escape(_CLOSE_INVOKE) + r'|\Z))',
    re.DOTALL,
)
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
REASONING_EFFORT_ALIASES: dict[str, str] = {
    "none": "low",
    "minimal": "low",
}


class GatewayError(Exception):
    """Base error raised by gateway internals."""


class BackendError(GatewayError):
    """Error reported by `muse-run --serve` or subprocess lifecycle failure."""

    def __init__(
        self,
        message: str,
        *,
        param: str | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.param = param
        self.code = code


class ValidationError(GatewayError, ValueError):
    """Client input validation error mapped to HTTP 400."""

    def __init__(
        self,
        message: str,
        *,
        param: str | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.param = param
        self.code = code


def _normalize_cache_key(raw: str) -> str:
    cleaned = raw.strip()
    if SAFE_ID_RE.fullmatch(cleaned):
        return cleaned
    return "pck_" + hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:32]


def _normalize_reasoning_effort(value: str | None) -> str:
    if value is None:
        return "xhigh"
    return REASONING_EFFORT_ALIASES.get(value, value)


def _normalize_response_format(fmt: dict[str, Any] | None) -> dict[str, Any] | None:
    if fmt is None:
        return None
    if not isinstance(fmt, dict):
        raise ValidationError(
            "response format must be an object", param="response_format"
        )
    ftype = fmt.get("type")
    if ftype in (None, "text"):
        return None
    if ftype == "json_object":
        return {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}
    if ftype == "json_schema":
        if isinstance(fmt.get("schema"), dict):
            return {"type": "json_schema", "json_schema": {"schema": fmt["schema"]}}
        js = fmt.get("json_schema")
        if isinstance(js, dict) and isinstance(js.get("schema"), dict):
            return {"type": "json_schema", "json_schema": {"schema": js["schema"]}}
        raise ValidationError(
            "json_schema response format requires a schema object",
            param="response_format",
        )
    raise ValidationError(
        f"unsupported response format type: {ftype!r}", param="response_format"
    )


def _normalize_stop(stop: str | list[str] | None) -> tuple[str, ...]:
    if stop is None:
        return ()
    items = [stop] if isinstance(stop, str) else list(stop)
    if len(items) > 4:
        raise ValidationError("stop supports at most 4 sequences", param="stop")
    cleaned: list[str] = []
    for item in items:
        if not isinstance(item, str) or not item:
            raise ValidationError(
                "stop sequences must be non-empty strings", param="stop"
            )
        cleaned.append(item)
    return tuple(cleaned)


class StopSequenceFilter:
    """Streaming stop-sequence detector that buffers only minimal marker prefixes."""

    def __init__(self, stops: tuple[str, ...]) -> None:
        self._stops = stops
        self._buf = ""
        self.matched = False

    def feed(self, text: str) -> str:
        if self.matched or not text:
            return ""
        if not self._stops:
            return text
        self._buf += text
        idx, _ = _find_first_marker(self._buf, self._stops)
        if idx != -1:
            out = self._buf[:idx]
            self._buf = ""
            self.matched = True
            return out
        cut = _safe_prefix_cut(self._buf, self._stops)
        if cut > 0:
            out = self._buf[:cut]
            self._buf = self._buf[cut:]
            return out
        return ""

    def flush(self) -> str:
        if self.matched or not self._buf:
            self._buf = ""
            return ""
        out = self._buf
        self._buf = ""
        return out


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
            if not isinstance(tool.get("name"), str) or not tool["name"].strip():
                raise ValidationError("namespace tool requires a name")
            if tool.get("tools") is not None and not isinstance(tool.get("tools"), list):
                raise ValidationError("namespace tool requires a list of tools")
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


def _filter_tools_by_names(
    tools: list[dict[str, Any]], names: set[str]
) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for tool in tools:
        if tool.get("type") == "namespace":
            ns_name = str(tool.get("name", ""))
            members: list[dict[str, Any]] = []
            for member in tool.get("tools") or []:
                fn = member.get("function", member)
                fname = str(fn.get("name", ""))
                full_name = f"{ns_name}.{fname}" if ns_name else fname
                if fname in names or full_name in names:
                    members.append(member)
            if members:
                ns_copy = dict(tool)
                ns_copy["tools"] = members
                filtered.append(ns_copy)
        else:
            fn = tool.get("function", tool)
            if str(fn.get("name", "")) in names:
                filtered.append(tool)
    return filtered


def _resolve_tool_choice(
    tools: list[dict[str, Any]] | None,
    tool_choice: Any,
) -> tuple[list[dict[str, Any]] | None, str | None, Any]:
    norm_tools = normalize_tools(tools)
    if tool_choice is None or tool_choice == "auto":
        return norm_tools, None, "auto"
    if tool_choice == "none":
        return None, None, "none"
    if tool_choice == "required":
        if not norm_tools:
            raise ValidationError(
                "tool_choice='required' requires at least one tool",
                param="tool_choice",
            )
        return (
            norm_tools,
            "You must call one of the available tools to respond to the user's request.",
            "required",
        )
    if isinstance(tool_choice, dict):
        tc_type = tool_choice.get("type")
        if tc_type == "function":
            fn_obj = tool_choice.get("function")
            name = (
                fn_obj.get("name")
                if isinstance(fn_obj, dict)
                else tool_choice.get("name")
            )
            if not isinstance(name, str) or not name.strip():
                raise ValidationError(
                    "tool_choice function requires a name", param="tool_choice"
                )
            if not norm_tools:
                raise ValidationError(
                    f"tool_choice references unknown tool {name!r}",
                    param="tool_choice",
                )
            filtered = _filter_tools_by_names(norm_tools, {name})
            if not filtered:
                raise ValidationError(
                    f"tool_choice references unknown tool {name!r}",
                    param="tool_choice",
                )
            return (
                filtered,
                f"You must call the tool `{name}` to respond to the user's request.",
                tool_choice,
            )
        if tc_type == "allowed_tools":
            if tool_choice.get("tools") is not None and not isinstance(tool_choice.get("tools"), list):
                raise ValidationError(
                    "tool_choice allowed_tools requires a list of tools",
                    param="tool_choice",
                )
            mode = tool_choice.get("mode", "auto")
            allowed_names: set[str] = set()
            for entry in tool_choice.get("tools") or []:
                if isinstance(entry, dict) and entry.get("type") == "function":
                    fn_obj = entry.get("function")
                    name = (
                        fn_obj.get("name")
                        if isinstance(fn_obj, dict)
                        else entry.get("name")
                    )
                    if isinstance(name, str) and name.strip():
                        allowed_names.add(name)
            if mode == "none":
                return None, None, tool_choice
            if not norm_tools:
                if mode == "required":
                    raise ValidationError(
                        "tool_choice allowed_tools requires at least one matching tool",
                        param="tool_choice",
                    )
                return None, None, tool_choice
            filtered = (
                _filter_tools_by_names(norm_tools, allowed_names)
                if allowed_names
                else []
            )
            if mode == "required":
                if not filtered:
                    raise ValidationError(
                        "tool_choice allowed_tools matches no provided tools",
                        param="tool_choice",
                    )
                return (
                    filtered,
                    "You must call one of the available tools to respond to the user's request.",
                    tool_choice,
                )
            if mode == "auto":
                return (filtered or None), None, tool_choice
            raise ValidationError(
                f"unsupported allowed_tools mode: {mode!r}", param="tool_choice"
            )
    raise ValidationError("unsupported tool_choice", param="tool_choice")


def _serialize_responses_tools(
    tools: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for tool in tools or []:
        if tool.get("type") == "namespace":
            ns_out = dict(tool)
            ns_out["tools"] = _serialize_responses_tools(tool.get("tools") or [])
            serialized.append(ns_out)
        else:
            fn = tool.get("function", tool)
            item: dict[str, Any] = {
                "type": "function",
                "name": str(fn.get("name", "")),
                "description": fn.get("description") or None,
                "parameters": fn.get("parameters") or {},
                "strict": bool(fn.get("strict", False)),
            }
            serialized.append(item)
    return serialized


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
        if role == "function":
            role = "tool"
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise ValidationError(f"unsupported message role: {role!r}")
        content = msg.get("content")
        filtered_content: Any = content
        if isinstance(content, list):
            kept_parts: list[dict[str, Any]] = []
            for part in content:
                if not isinstance(part, dict):
                    raise ValidationError("only text content is supported")
                ptype = part.get("type")
                if role == "user" and ptype in ("input_image", "image_url"):
                    kept_parts.append({"type": ptype})
                    continue
                if ptype == "refusal" and role == "assistant":
                    continue
                if ptype not in ("text", "input_text", "output_text") or not isinstance(
                    part.get("text"), str
                ):
                    raise ValidationError("only text content is supported")
                kept_parts.append(part)
            filtered_content = kept_parts
        elif content is not None and not isinstance(content, str):
            raise ValidationError("expected text content")
        item: dict[str, Any] = {"role": role, "content": filtered_content}
        if isinstance(msg.get("name"), str) and msg["name"].strip():
            item["name"] = msg["name"]
        if isinstance(msg.get("tool_call_id"), str) and msg["tool_call_id"].strip():
            item["tool_call_id"] = msg["tool_call_id"]
        if isinstance(msg.get("timestamp"), str):
            item["timestamp"] = msg["timestamp"]
        if role == "assistant" and msg.get("recipient") == "commentary":
            item["recipient"] = "commentary"
        if role == "assistant" and "tool_calls" in msg and msg["tool_calls"] is not None:
            if not isinstance(msg["tool_calls"], list):
                raise ValidationError("tool_calls must be a list")
            fixed_tcs: list[dict[str, Any]] = []
            for tc in msg["tool_calls"]:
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
        if messages and messages[0].get("_request_instructions"):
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
        tcs = m.get("tool_calls") if isinstance(m, dict) else None
        if not isinstance(tcs, list):
            continue
        for tc in tcs:
            if not isinstance(tc, dict):
                continue
            fn_obj = tc.get("function")
            if not isinstance(fn_obj, dict):
                continue
            tc_id = tc.get("id")
            fname = fn_obj.get("name")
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
                if isinstance(output, list):
                    if any(
                        not isinstance(x, dict)
                        or x.get("type") not in ("text", "input_text", "output_text")
                        or not isinstance(x.get("text"), str)
                        for x in output
                    ):
                        raise ValidationError("only text tool outputs supported")
                    output = "".join(x["text"] for x in output)
                else:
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
        if "tool_calls" in entry and entry["tool_calls"] is not None and not isinstance(entry["tool_calls"], list):
            raise ValidationError("tool_calls must be a list")
        if role:
            msg_item: dict[str, Any] = {
                "role": role,
                "content": entry.get("content", ""),
                **({"name": entry["name"]} if "name" in entry else {}),
                **(
                    {"tool_call_id": entry["tool_call_id"]}
                    if "tool_call_id" in entry
                    else {}
                ),
                **({
                    "tool_calls": entry["tool_calls"]
                } if "tool_calls" in entry and entry["tool_calls"] is not None else {}),
            }
            if role == "assistant" and entry.get("phase") == "commentary":
                msg_item["recipient"] = "commentary"
            messages.append(msg_item)
        else:
            raise ValidationError(f"unsupported Responses input item: {etype!r}")
    return messages


class MetaAtemTemplate:
    """Renders Meta ATEM prompts using the repo's official Jinja2 template."""

    def __init__(
        self,
        template_path: Path = model_dir() / "target/chat_template.jinja",
        *,
        bos_token: str = DEFAULT_BOS_TOKEN,
    ) -> None:
        from jinja2 import TemplateError
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        self._template_error_cls = TemplateError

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
        reasoning_effort = _normalize_reasoning_effort(reasoning_effort)
        if reasoning_effort not in REASONING_EFFORT_MAP:
            raise ValidationError(
                f"Unsupported reasoning_effort: {reasoning_effort!r}. "
                f"Expected one of: {', '.join(REASONING_EFFORT_MAP)}."
            )
        norm_tools = normalize_tools(tools)
        norm_messages = _normalize_messages_for_template(messages)
        try:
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
        except (self._template_error_cls, TypeError) as exc:
            raise ValidationError(f"template rendering failed: {exc}") from exc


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
    stripped = raw_val.strip()
    if not ptype and isinstance(prop_schema.get("anyOf"), list):
        sub_schemas = prop_schema["anyOf"]
        if stripped == "null" and any(isinstance(s, dict) and s.get("type") == "null" for s in sub_schemas):
            return None
        non_null = [s for s in sub_schemas if isinstance(s, dict) and s.get("type") != "null"]
        if len(non_null) == 1:
            return _coerce_param_value(raw_val, non_null[0])
        if len(non_null) > 1:
            ordered = sorted(non_null, key=lambda s: 0 if s.get("type") != "string" else 1)
            for sub in ordered:
                coerced = _coerce_param_value(raw_val, sub)
                if coerced is not raw_val and coerced != raw_val:
                    return coerced
            return raw_val
    if not ptype and isinstance(prop_schema.get("oneOf"), list):
        sub_schemas = prop_schema["oneOf"]
        if stripped == "null" and any(isinstance(s, dict) and s.get("type") == "null" for s in sub_schemas):
            return None
        non_null = [s for s in sub_schemas if isinstance(s, dict) and s.get("type") != "null"]
        if len(non_null) == 1:
            return _coerce_param_value(raw_val, non_null[0])
        if len(non_null) > 1:
            ordered = sorted(non_null, key=lambda s: 0 if s.get("type") != "string" else 1)
            for sub in ordered:
                coerced = _coerce_param_value(raw_val, sub)
                if coerced is not raw_val and coerced != raw_val:
                    return coerced
            return raw_val
    if isinstance(ptype, list):
        non_null = [t for t in ptype if t != "null"]
        if raw_val.strip() == "null" and "null" in ptype:
            return None
        ptype = non_null[0] if non_null else None
    if ptype == "string":
        return raw_val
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
            val = float(stripped)
        except ValueError:
            return raw_val
        if not math.isfinite(val):
            return raw_val
        return val
    if ptype in ("object", "array"):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return raw_val
    return raw_val


def _sanitize_non_finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _sanitize_non_finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_non_finite(v) for v in value]
    return value


def parse_atem_tool_calls(
    text: str,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
) -> list[ParsedToolCall]:
    """Parse all `<atem:invoke>` blocks from an ATEM tool call message."""
    schemas = tool_schemas or {}
    calls: list[ParsedToolCall] = []
    for inv in _INVOKE_RE.finditer(text):
        name = html.unescape(inv.group(1)).strip()
        if name not in schemas and "." in name:
            prefix, tail = name.rsplit(".", 1)
            if tail in schemas and (prefix == tail or prefix in ("functions", "default", "tools")):
                name = tail
        body = inv.group(2)
        schema = schemas.get(name) or {}
        props = schema.get("properties") if isinstance(schema, dict) else None
        props = props if isinstance(props, dict) else {}
        args: dict[str, Any] = {}
        for param in _PARAM_RE.finditer(body):
            pname = html.unescape(param.group(1))
            pval = param.group(2)
            args[pname] = _coerce_param_value(pval, props.get(pname))
        try:
            arguments = json.dumps(args, ensure_ascii=False, allow_nan=False)
        except ValueError:
            arguments = json.dumps(_sanitize_non_finite(args), ensure_ascii=False, allow_nan=False)
        calls.append(
            ParsedToolCall(
                id=new_safe_id("call"),
                name=name,
                arguments=arguments,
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

    @property
    def in_reasoning(self) -> bool:
        return self._state == "body" and self._recipient == "self"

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
            after = buf[len("assistant"):]
            if not after:
                if not final:
                    return False
                self._state = "body"
                self._recipient = "user"
                return True
            # Only strip when followed by `< |` or `to=` (possibly after
            # whitespace). Plain text like "assistant to the manager" stays.
            stripped_after = after.lstrip(" \t\r\n")
            if stripped_after.startswith("<" + "|") or stripped_after.startswith("to="):
                if stripped_after != after:
                    self._buf = stripped_after
                else:
                    self._buf = after
                return True
            if not final and (
                not stripped_after
                or ("<" + "|").startswith(stripped_after)
                or "to=".startswith(stripped_after)
            ):
                return False
            if after[0] in (" ", "\t", "\r", "\n"):
                self._state = "body"
                self._recipient = "user"
                return True
            if after.startswith(ATEM_OPEN):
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
                self._state = "body"
                self._recipient = "user"
                return True
            lt = buf.find("<")
            bad_lt = lt != -1 and not "<|message|>".startswith(buf[lt:])
            if len(buf) <= 256 and "\n" not in buf and "\r" not in buf and not bad_lt:
                return False
            self._state = "body"
            self._recipient = "user"
            return True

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

        # Tool recipient body: buffer until stop marker or final.
        idx, marker = _find_first_marker(buf, STOP_MARKERS)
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
        stop_idx, marker = _find_first_marker(buf, STOP_MARKERS)
        _cp = "</" + "atem:parameter>"
        _ci = "</" + "atem:invoke>"
        search_from = 0
        while True:
            close_idx = buf.find(ATEM_CLOSE, search_from)
            if close_idx == -1 or (stop_idx != -1 and close_idx > stop_idx):
                break
            end_pos = close_idx + len(ATEM_CLOSE)
            prefix = buf[:end_pos]
            rest = buf[end_pos:].lstrip(" \t\r\n")
            balanced = (prefix.count("<atem:invoke") > 0 and prefix.count("<atem:invoke") == prefix.count(_ci) and prefix.count("<atem:parameter") == prefix.count(_cp) and not (rest.startswith(_cp) or rest.startswith(_ci) or rest.startswith(ATEM_CLOSE)))
            if balanced:
                block = buf[:end_pos]
                calls = parse_atem_tool_calls(block, self.tool_schemas)
                if calls:
                    for call in calls:
                        events.append(("tool_call", call))
                else:
                    events.append(("commentary" if self._return_recipient == "commentary" else "text", block))
                self._buf = buf[end_pos:]
                self._state = "body"
                self._recipient = self._return_recipient
                return True
            search_from = close_idx + len(ATEM_CLOSE)
        if stop_idx != -1 and marker is not None:
            block = buf[:stop_idx]
            calls = parse_atem_tool_calls(block, self.tool_schemas)
            if calls:
                for call in calls:
                    events.append(("tool_call", call))
            else:
                events.append(("commentary" if self._return_recipient == "commentary" else "text", block))
            self._buf = buf[stop_idx + len(marker) :]
            self._state = "header"
            self._recipient = ""
            return True
        if final:
            calls = parse_atem_tool_calls(buf, self.tool_schemas)
            if calls:
                for call in calls:
                    events.append(("tool_call", call))
            else:
                events.append(("commentary" if self._return_recipient == "commentary" else "text", buf))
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
        if decoded.endswith("\ufffd") and len(self._ids) < 8:
            return ""
        self._ids.clear()
        return decoded

    def flush(self) -> str:
        if not self._ids:
            return ""
        decoded = self._tokenizer.decode(self._ids, skip_special_tokens=False)
        self._ids.clear()
        return decoded
