"""Backend protocol, engine configuration, declarative metrics schema, and `muse-run --serve` adapter."""

from __future__ import annotations

import asyncio
import collections
import contextlib
import dataclasses
import json
import logging
import os
import signal
import subprocess
import threading
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .atem import BackendError, ValidationError, validate_safe_id
from .inference_log import event
from .model_dir import model_dir
from .sampling import TEMPERATURE, TOP_K, TOP_P
from .serve_mux import ServeMux

DEFAULT_MODEL_NAME = "muse-glimmer-1.5-30b"
DEFAULT_KV_CACHE_RAM_MIB = 16384
DEFAULT_KV_CACHE_VRAM_MIB = 0
DEFAULT_KV_CACHE_MAX_SESSIONS = 32
MAX_QUEUED_REQUESTS = 32


@dataclasses.dataclass
class EngineConfig:
    binary: Path = Path("build-native-hip/muse-run")
    model: Path = model_dir() / "glimmer-target.mi50"
    mode: str = "grouped"
    kv_mode: str = "q4"
    capacity: int = 8192
    chunk: int = 512
    max_tokens: int = 512
    temp: float = TEMPERATURE
    top_k: int = TOP_K
    top_p: float = TOP_P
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
    fuse_gate_up: bool = False
    inv_shift: int | None = None
    inv_compact: bool = False
    adapters_dir: Path = model_dir() / "adapters"
    adapter: str | None = None
    adapter_strength: float | None = None
    assistant: Path | None = None
    draft_block: str = "adaptive"
    spec_draft_sampling: str = "off"
    profile_draft: bool = False
    prompt_lookup: bool = False
    draft_policy: str | None = None
    agent_checkpoints: bool = False
    cancel_timeout_s: float = 10.0
    ack_timeout_s: float = 30.0
    kv_cache_tail_checkpoint: bool = False
    vision: Path | None = None
    vision_a8: bool = False
    vision_max_tokens: int = 1024
    trace: bool = False
    trace_flag: Path | None = None
    batch_slots: int = 1

    def tracing(self) -> bool:
        try:
            return self.trace or (self.trace_flag is not None and self.trace_flag.is_file())
        except OSError as exc:
            event("trace_flag_error", level=logging.WARNING, errno=exc.errno)
            return False

    def __post_init__(self) -> None:
        if self.batch_slots not in (1, 2, 3):
            raise ValueError("--batch-slots must be in 1..3")
        if not 1 <= self.vision_max_tokens <= 4096:
            raise ValueError("--vision-max-tokens must be in 1..4096")
        if self.vision_a8 and (self.vision is None or not self.adaptive_split_k):
            raise ValueError("--vision-a8 requires --vision and --adaptive-split-k")
        if self.fuse_gate_up and not self.adaptive_split_k:
            raise ValueError("--fuse-gate-up requires --adaptive-split-k")
        if self.inv_compact and (not self.adaptive_split_k or self.kv_mode != 'q4'):
            raise ValueError("--inv-compact requires --adaptive-split-k and --kv-mode q4")
        if self.inv_shift is not None and not 7 <= self.inv_shift <= 9:
            raise ValueError("--inv-shift must be in 7..9")
        if self.agent_checkpoints:
            self.chunk = self.kv_cache_checkpoint_tokens = 512
            if not self.kv_cache_vram_mib and not self.kv_cache_ram_mib:
                self.kv_cache_vram_mib = 512

        if self.batch_slots > 1:
            if self.prompt_lookup or min(self.chunk, self.capacity) < 16 * self.batch_slots:
                raise ValueError("multi-slot requires chunk >= 16 * slots and no prompt lookup")
            if self.kv_cache_vram_mib <= 0:
                raise ValueError("multi-slot requires a positive --kv-cache-vram-mib budget")
        if self.kv_cache_tail_checkpoint and not (
            self.kv_cache_vram_mib or self.kv_cache_ram_mib
        ):
            raise ValueError("--kv-cache-tail-checkpoint requires a cache budget")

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
        if self.batch_slots > 1:
            cmd.extend(["--batch-slots", str(self.batch_slots)])
        if self.warmup:
            cmd.append("--warmup")
        if self.no_graph:
            cmd.append("--no-graph")
        if self.adaptive_split_k:
            cmd.append("--adaptive-split-k")
        if self.fuse_gate_up:
            cmd.append("--fuse-gate-up")
        if self.inv_shift is not None:
            cmd.extend(["--inv-shift", str(self.inv_shift)])
        if self.inv_compact:
            cmd.append("--inv-compact")
        if self.adapter is not None:
            cmd.extend(["--adapters-dir", str(self.adapters_dir), "--adapter", self.adapter])
        if self.adapter_strength is not None:
            cmd.extend(["--adapter-strength", str(self.adapter_strength)])
        if self.assistant is not None:
            cmd.extend(["--assistant", str(self.assistant)])
        if self.profile_draft:
            cmd.append("--profile-draft")
        if self.spec_draft_sampling != "off":
            cmd.extend(["--spec-draft-sampling", self.spec_draft_sampling])
        if self.prompt_lookup:
            cmd.append("--prompt-lookup")
        if self.agent_checkpoints:
            cmd.append("--agent-checkpoints")
        if self.kv_cache_tail_checkpoint:
            cmd.append("--kv-cache-tail-checkpoint")
        if self.draft_policy:
            cmd.extend(["--draft-policy", self.draft_policy])
        if self.assistant is not None or self.prompt_lookup:
            cmd.extend(["--draft-block", str(self.draft_block)])
        if self.vision is not None:
            cmd.extend(["--vision", str(self.vision)])
        if self.vision_a8:
            cmd.append("--vision-a8")
        return cmd


@dataclasses.dataclass(frozen=True)
class MetricSpec:
    dict_key: str
    prom_name: str
    attr: str
    stat_key: str
    cast: type[int | float]
    recent_round: int | None = None
    dflash_only: bool = False


SPECULATION_STAT_KEYS: tuple[str, ...] = (
    "lookup_hits",
    "lookup_accepted",
    "lookup_ms",
    "verify_ms",
    "draft_source",
    "spec_sampling_mode", "spec_fallback_reason", "draft_sample_ms", "target_sample_ms",
    "rejection_ms", "accepted_tokens", "rejected_tokens", "tokens_per_cycle",
    "spec_ms_per_token", "spec_speedup",
    "verified_emitted", "standalone_tokens", "calibration_cycles", "calibration_ms",
    "recomputed_tokens",
    "checkpoint_restore_ms",
    "ms_per_emitted_token",
)

COUNTER_METRICS: tuple[MetricSpec, ...] = (
    MetricSpec("requests_total", "muse_requests_total", "requests_total", "", int),
    MetricSpec(
        "requests_succeeded",
        "muse_requests_succeeded_total",
        "requests_succeeded",
        "",
        int,
    ),
    MetricSpec(
        "requests_failed", "muse_requests_failed_total", "requests_failed", "", int
    ),
    MetricSpec(
        "requests_cancelled",
        "muse_requests_cancelled_total",
        "requests_cancelled",
        "",
        int,
    ),
    MetricSpec(
        "prompt_tokens_total",
        "muse_prompt_tokens_total",
        "prompt_tokens_total",
        "",
        int,
    ),
    MetricSpec(
        "prefill_tokens_run_total",
        "muse_prefill_tokens_run_total",
        "prefill_tokens_run_total",
        "",
        int,
    ),
    MetricSpec(
        "prefill_cache_hit_tokens_total",
        "muse_prefill_cache_hit_tokens_total",
        "prefill_cache_hit_tokens_total",
        "",
        int,
    ),
    MetricSpec(
        "generated_tokens_total",
        "muse_generated_tokens_total",
        "generated_tokens_total",
        "",
        int,
    ),
    MetricSpec(
        "subprocess_restarts_total",
        "muse_subprocess_restarts_total",
        "subprocess_restarts_total",
        "",
        int,
    ),
)

LAST_STAT_METRICS: tuple[MetricSpec, ...] = (
    MetricSpec("ttft_ms", "muse_ttft_ms", "last_ttft_ms", "ttft_ms", float, 2),
    MetricSpec(
        "prefill_tok_s",
        "muse_prefill_tok_s",
        "last_prefill_tok_s",
        "prefill_tok_s",
        float,
        2,
    ),
    MetricSpec(
        "decode_tok_s",
        "muse_decode_tok_s",
        "last_decode_tok_s",
        "decode_tok_s",
        float,
        2,
    ),
    MetricSpec(
        "decode_p50_ms",
        "muse_decode_p50_ms",
        "last_decode_p50_ms",
        "decode_p50_ms",
        float,
        2,
    ),
    MetricSpec(
        "decode_p95_ms",
        "muse_decode_p95_ms",
        "last_decode_p95_ms",
        "decode_p95_ms",
        float,
        2,
    ),
    MetricSpec(
        "peak_vram_mib",
        "muse_peak_vram_mib",
        "last_peak_vram_mib",
        "peak_vram_mib",
        int,
    ),
    MetricSpec(
        "total_vram_mib",
        "muse_total_vram_mib",
        "last_total_vram_mib",
        "total_vram_mib",
        int,
    ),
    MetricSpec(
        "cache_bytes", "muse_kv_cache_bytes", "last_cache_bytes", "cache_bytes", int
    ),
    MetricSpec(
        "vram_cache_bytes",
        "muse_kv_cache_vram_bytes",
        "last_vram_cache_bytes",
        "vram_cache_bytes",
        int,
    ),
    MetricSpec(
        "vram_hits", "muse_kv_cache_vram_hits", "last_vram_hits", "vram_hits", int, -1
    ),
    MetricSpec(
        "ram_hits", "muse_kv_cache_ram_hits", "last_ram_hits", "ram_hits", int, -1
    ),
    MetricSpec(
        "vram_demotions",
        "muse_kv_cache_vram_demotions",
        "last_vram_demotions",
        "vram_demotions",
        int,
        -1,
    ),
    MetricSpec(
        "evictions", "muse_kv_cache_evictions", "last_evictions", "evictions", int
    ),
    MetricSpec("save_ms", "muse_kv_cache_save_ms", "last_save_ms", "save_ms", float, 2),
    MetricSpec(
        "restore_ms",
        "muse_kv_cache_restore_ms",
        "last_restore_ms",
        "restore_ms",
        float,
        2,
    ),
    MetricSpec(
        "dflash_cycles",
        "muse_dflash_cycles",
        "last_dflash_cycles",
        "dflash_cycles",
        int,
        -1,
        True,
    ),
    MetricSpec(
        "dflash_accept_rate",
        "muse_dflash_accept_rate",
        "last_dflash_accept_rate",
        "dflash_accept_rate",
        float,
        4,
        True,
    ),
    MetricSpec(
        "dflash_mean_tokens_per_cycle",
        "muse_dflash_mean_tokens_per_cycle",
        "last_dflash_mean_tokens_per_cycle",
        "dflash_mean_tokens_per_cycle",
        float,
        2,
        True,
    ),
    MetricSpec(
        "dflash_block_transitions",
        "muse_dflash_block_transitions",
        "last_dflash_block_transitions",
        "dflash_block_transitions",
        int,
        -1,
        True,
    ),
    MetricSpec(
        "dflash_bypass_steps",
        "muse_dflash_bypass_steps",
        "last_dflash_bypass_steps",
        "dflash_bypass_steps",
        int,
        -1,
        True,
    ),
)

_PROM_ORDER: tuple[tuple[str, str], ...] = (
    ("alive", "muse_engine_alive"),
    ("active_requests", "muse_active_requests"),
    ("queued_requests", "muse_queued_requests"),
    *((s.dict_key, s.prom_name) for s in COUNTER_METRICS),
    *((s.dict_key, s.prom_name) for s in LAST_STAT_METRICS[:7]),
    ("queue_ms", "muse_queue_ms"),
    ("tokenizer_ms", "muse_tokenizer_ms"),
    ("suffix_ms", "muse_suffix_ms"),
    *((s.dict_key, s.prom_name) for s in LAST_STAT_METRICS[7:15]),
    ("kv_cache_ram_mib", "muse_kv_cache_ram_mib"),
    ("kv_cache_vram_mib", "muse_kv_cache_vram_mib"),
    ("kv_cache_max_sessions", "muse_kv_cache_max_sessions"),
)

_DFLASH_PROM_ORDER: tuple[tuple[str, str], ...] = (
    ("dflash_active", "muse_dflash_active"),
    *((s.dict_key, s.prom_name) for s in LAST_STAT_METRICS[15:]),
    ("responses_in_ram", "muse_responses_in_ram"),
)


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
    last_speculation: dict[str, Any] = dataclasses.field(default_factory=dict)
    last_dflash_active: bool = False
    last_dflash_cycles: int = 0
    last_dflash_accept_rate: float = 0.0
    last_dflash_mean_tokens_per_cycle: float = 0.0
    last_dflash_block_transitions: int = 0
    last_dflash_bypass_steps: int = 0


def _dflash_verified(stats: dict[str, Any]) -> bool:
    # The native dflash flag includes Auto cooldown and lookup-only turns.
    return bool(
        stats.get("dflash")
        and stats.get("dflash_cycles", 0) > stats.get("lookup_hits", 0)
    )


def record_final_stats(
    metrics: MetricsSnapshot, stats: dict[str, Any], prompt_fallback: int
) -> None:
    prompt_toks = int(stats.get("prompt_tokens", prompt_fallback))
    prefill_run = int(stats.get("prefill_tokens_run", prompt_toks))
    out_ids = stats.get("out_ids")
    gen_toks = int(
        stats.get(
            "generated_tokens", len(out_ids) if isinstance(out_ids, list) else 0
        )
    )
    metrics.prompt_tokens_total += prompt_toks
    metrics.prefill_tokens_run_total += prefill_run
    metrics.generated_tokens_total += gen_toks
    metrics.prefill_cache_hit_tokens_total += max(0, prompt_toks - prefill_run)
    dflash_active = _dflash_verified(stats)
    for spec in LAST_STAT_METRICS:
        if spec.dflash_only:
            value = stats.get(spec.stat_key, 0) if dflash_active else 0
            setattr(metrics, spec.attr, spec.cast(value))
        elif spec.stat_key in stats:
            setattr(metrics, spec.attr, spec.cast(stats[spec.stat_key]))
    metrics.last_speculation = {
        name: stats[name] for name in SPECULATION_STAT_KEYS if name in stats
    }
    metrics.last_dflash_active = dflash_active


def build_request_entry(
    *,
    request_id: str,
    endpoint: str,
    session_id: str,
    workspace_id: str,
    model: str,
    status: str,
    prompt_tokens: int,
    queue_ms: float = 0.0,
    tokenizer_ms: float = 0.0,
    stats: dict[str, Any] | None = None,
    error_message: str | None = None,
) -> dict[str, Any]:
    st = stats or {}
    prompt_toks = int(st.get("prompt_tokens", prompt_tokens))
    prefill_run = int(st.get("prefill_tokens_run", prompt_toks))
    cached = int(st.get("cached_tokens", max(0, prompt_toks - prefill_run)))
    out_ids = st.get("out_ids")
    gen_toks = int(
        st.get("generated_tokens", len(out_ids) if isinstance(out_ids, list) else 0)
    )
    entry: dict[str, Any] = {
        "request_id": request_id,
        "endpoint": endpoint,
        "session_id": session_id,
        "workspace_id": workspace_id,
        "model": model,
        "status": status,
        "timestamp": time.time(),
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached,
        "prefill_tokens_run": prefill_run,
        "generated_tokens": gen_toks,
        "suffix_ms": round(float(st.get("suffix_ms", 0.0)), 2),
        "queue_ms": round(float(queue_ms), 2),
        "tokenizer_ms": round(float(tokenizer_ms), 2),
        "dflash": _dflash_verified(st),
        "error_message": error_message,
    }
    for spec in LAST_STAT_METRICS:
        if spec.recent_round is None:
            continue
        raw = spec.cast(st.get(spec.stat_key, 0))
        entry[spec.dict_key] = (
            raw if spec.recent_round < 0 else round(float(raw), spec.recent_round)
        )
    entry.update({k: st[k] for k in SPECULATION_STAT_KEYS if k in st})
    return entry


def build_health(
    *,
    config: EngineConfig,
    metrics: MetricsSnapshot,
    alive: bool,
    pid: int | None,
    busy: bool,
    queued: int,
    responses_in_ram: int,
) -> dict[str, Any]:
    return {
        "status": "ok" if alive else "degraded",
        "engine": {
            "alive": alive,
            "pid": pid,
            "busy": busy,
            "queued_requests": queued,
            "mode": config.mode,
            "kv_mode": config.kv_mode,
            "kv_cache_ram_mib": config.kv_cache_ram_mib,
            "kv_cache_vram_mib": config.kv_cache_vram_mib,
            "kv_cache_max_sessions": config.kv_cache_max_sessions,
            "kv_cache_block_tokens": config.kv_cache_block_tokens,
            "kv_cache_checkpoint_tokens": config.kv_cache_checkpoint_tokens,
            "capacity": config.capacity,
            "chunk": config.chunk,
            "adaptive_split_k": config.adaptive_split_k,
            "assistant": bool(config.assistant is not None),
            "prompt_lookup": config.prompt_lookup,
            "draft_policy": config.draft_policy,
            "spec_draft_sampling": config.spec_draft_sampling,
            "agent_checkpoints": config.agent_checkpoints,
            "kv_cache_tail_checkpoint": config.kv_cache_tail_checkpoint,
            "draft_block": config.draft_block
            if config.assistant or config.prompt_lookup
            else None,
            "adapter": config.adapter,
            "restarts": metrics.subprocess_restarts_total,
        },
        "responses_in_ram": responses_in_ram,
        "uptime_s": round(time.time() - metrics.started_at, 3),
    }


def build_metrics_dict(
    *,
    config: EngineConfig,
    metrics: MetricsSnapshot,
    alive: bool,
    active: bool,
    queued: int,
    tokenizer_ms: float,
    queue_ms: float,
    suffix_ms: float,
    responses_in_ram: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "alive": 1 if alive else 0,
        "active_requests": 1 if active else 0,
        "queued_requests": queued,
    }
    for spec in COUNTER_METRICS:
        out[spec.dict_key] = getattr(metrics, spec.attr)
    for spec in LAST_STAT_METRICS[:7]:
        out[spec.dict_key] = getattr(metrics, spec.attr)
    for spec in LAST_STAT_METRICS[7:15]:
        out[spec.dict_key] = getattr(metrics, spec.attr)
    out["tokenizer_ms"] = tokenizer_ms
    out["queue_ms"] = queue_ms
    out["suffix_ms"] = suffix_ms
    out.update(metrics.last_speculation)
    out["dflash_active"] = 1 if metrics.last_dflash_active else 0
    for spec in LAST_STAT_METRICS[15:]:
        out[spec.dict_key] = getattr(metrics, spec.attr)
    out["kv_cache_ram_mib"] = config.kv_cache_ram_mib
    out["kv_cache_vram_mib"] = config.kv_cache_vram_mib
    out["kv_cache_max_sessions"] = config.kv_cache_max_sessions
    out["responses_in_ram"] = responses_in_ram
    return out


def format_metrics_prometheus(
    metrics_dict_obj: dict[str, Any], metrics: MetricsSnapshot
) -> str:
    lines = [f"{prom} {metrics_dict_obj[key]}" for key, prom in _PROM_ORDER]
    lines.extend(
        f"muse_{k} {v}"
        for k, v in metrics.last_speculation.items()
        if isinstance(v, (int, float))
    )
    if "spec_sampling_mode" in metrics.last_speculation:
        mode = metrics.last_speculation["spec_sampling_mode"]
        reason = metrics.last_speculation.get("spec_fallback_reason", "")
        lines.append(f'muse_spec_sampling_info{{mode="{mode}",fallback="{reason}"}} 1')
    lines.extend(
        f"{prom} {metrics_dict_obj[key]}" for key, prom in _DFLASH_PROM_ORDER
    )
    for name in ("active_slots", "batch_slots", "batch_size", "queue_wait_ms",
                 "e2e_ttft_ms", "inter_token_ms", "total_decode_tok_s",
                 "dflash_active_slots", "dflash_acceptance_ratio",
                 "active_kv_bytes", "effective_l1_bytes"):
        if name in metrics_dict_obj:
            lines.append(f"muse_{name} {metrics_dict_obj[name]}")
    return "\n".join(lines) + "\n"


@dataclasses.dataclass
class GenerationResult:
    request_id: str
    out_ids: list[int]
    stats: dict[str, Any]
    cancelled: bool = False


@runtime_checkable
class GenerationBackend(Protocol):
    """Port implemented by `MuseServeBackend` in production and `InMemoryBackend` in tests."""

    config: EngineConfig
    metrics: MetricsSnapshot
    recent_requests: collections.deque[dict[str, Any]]
    tokenizer_ms: float
    queue_ms: float
    suffix_ms: float

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def is_alive(self) -> bool: ...
    def has_active_request(self) -> bool: ...
    def active_request_snapshot(self) -> dict[str, Any] | None: ...
    def cancel_request(
        self, request_id: str, workspace_id: str | None = None
    ) -> bool: ...
    def stream_generate(
        self,
        *,
        ids: list[int],
        rgb: bytes = b"",
        max_tokens: int,
        temp: float,
        top_k: int,
        top_p: float,
        seed: int,
        request_id: str,
        session_id: str,
        workspace_id: str,
        is_disconnected: Callable[[], asyncio.Future[bool]] | None = None,
        tokenizer_ms: float = 0.0,
        endpoint: str = "internal",
        model_name: str = "",
        text_stops: bool = False,
    ) -> AsyncIterator[tuple[str, Any]]: ...
    def health(self, responses_in_ram: int) -> dict[str, Any]: ...
    def metrics_dict(self, responses_in_ram: int) -> dict[str, Any]: ...
    def metrics_prometheus(self, responses_in_ram: int) -> str: ...


class MuseServeBackend:
    """Manages one serial or multiplexed `muse-run --serve` subprocess with JSONL streaming."""

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self._mux = ServeMux(self) if config.batch_slots > 1 else None
        self.metrics = MetricsSnapshot()
        self._state_lock = threading.Lock()
        self._active_token_ack: bool = False
        self._stop_ack_for: str | None = None
        self._active_client_cancelled: threading.Event | None = None
        self._active_token_consumed: asyncio.Event | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_thread: threading.Thread | None = None
        self._reader_thread: threading.Thread | None = None
        self._lock = asyncio.Lock()
        self._proc_lock = threading.Lock()
        self._active_request_id: str | None = None
        self._active_workspace_id: str | None = None
        self._cancel_sent_for: str | None = None
        self._stop_reason_for: dict[tuple[str, str], str] = {}
        self._active_request_meta: dict[str, Any] | None = None
        self._queued_waiters: dict[tuple[str, str], tuple[asyncio.Task[bool], threading.Event]] = {}
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self.tokenizer_ms = 0.0
        self.queue_ms = 0.0
        self.suffix_ms = 0.0
        self._active_runner: asyncio.Task[None] | None = None
        self._started_once = False
        self.recent_requests: collections.deque[dict[str, Any]] = collections.deque(
            maxlen=200
        )

    def start(self) -> None:
        with self._proc_lock:
            if self._proc is not None and self._proc.poll() is None:
                return
            is_restart = self._started_once
            if self._proc is not None:
                self._close_pipes(self._proc)
            env = os.environ.copy()
            env.pop("HSA_OVERRIDE_GFX_VERSION", None)
            env.pop("MUSE_API_KEYS", None)
            cmd = self.config.build_command()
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
            self._started_once = True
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
            event("engine_start", pid=proc.pid, restart=is_restart,
                  capacity=self.config.capacity, chunk=self.config.chunk,
                  kv_mode=self.config.kv_mode, adapter=self.config.adapter,
                  assistant=bool(self.config.assistant), vision=bool(self.config.vision))

    def _drain_stderr(self, proc: subprocess.Popen[str]) -> None:
        if proc.stderr is None:
            return
        for line in proc.stderr:
            if line.startswith('{"event":"layers'):
                try:
                    record = json.loads(line)
                    name = record["event"]
                    fields = {k: record[k] for k in ("request_id", "phase", "pos", "rows")}
                    if name == "layers":
                        fields["layers"] = record["layers"]
                    elif name in ("layers_start", "layers_aborted"):
                        fields.update(count=record["count"], submitted=record["submitted"])
                    else:
                        raise ValueError("unknown trace event")
                    event(name, pid=proc.pid, **fields)
                except (KeyError, ValueError, TypeError):
                    event("invalid_layer_trace", level=logging.WARNING, pid=proc.pid)
                continue
            message = line.strip()[:1024]
            if message:
                event("engine_stderr", level=logging.WARNING, pid=proc.pid,
                      request_id=self._active_request_id, message=message)

    def is_alive(self) -> bool:
        with self._proc_lock:
            return self._proc is not None and self._proc.poll() is None

    def has_active_request(self) -> bool:
        return self.active_count() > 0

    def active_count(self) -> int:
        return len(self._mux.active) if self._mux else int(self._active_request_id is not None)

    def stop(self) -> None:
        if self._mux:
            self._mux.shutdown()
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
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        pass

        self._close_pipes(proc)
        event("engine_stop", pid=proc.pid, returncode=proc.returncode)

    def _close_pipes(self, proc: subprocess.Popen[str]) -> None:
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=1)
            self._reader_thread = None
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=1)
            self._stderr_thread = None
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

    def stop_request(self, request_id: str, workspace_id: str | None = None) -> bool:
        """Stop the active request via the token_ack protocol when possible.

        With `token_ack` the worker replies with `stop` instead of SIGUSR1, so
        the subprocess stays in sync for the next request. Otherwise fall back
        to SIGUSR1 via `cancel_request()`.
        """
        if self._mux:
            return self._mux.cancel(request_id, workspace_id, stop=True)
        with self._state_lock:
            active = self._active_request_id == request_id and workspace_id in (None, self._active_workspace_id)
            token_ack = self._active_token_ack
            cancel_sent = self._cancel_sent_for == request_id
        if active and token_ack and not cancel_sent:
            with self._state_lock:
                if self._active_workspace_id is None or self._active_request_id != request_id or self._cancel_sent_for == request_id:
                    pass
                else:
                    self._stop_reason_for[(self._active_workspace_id, request_id)] = "stop_sequence"
                    self._stop_ack_for = request_id
                    client_cancelled = self._active_client_cancelled
                    token_consumed = self._active_token_consumed
                    if client_cancelled is not None:
                        client_cancelled.set()
                    if token_consumed is not None:
                        token_consumed.set()
                    return True
        ok = self.cancel_request(request_id, workspace_id=workspace_id)
        if (ok and self._active_workspace_id is not None
                and workspace_id in (None, self._active_workspace_id)
                and self._cancel_sent_for == request_id):
            self._stop_reason_for[(self._active_workspace_id, request_id)] = "stop_sequence"
        return ok

    def cancel_request(self, request_id: str, workspace_id: str | None = None) -> bool:
        """Cancel a queued lock acquisition or signal the active worker."""
        if self._mux:
            return self._mux.cancel(request_id, workspace_id)
        if workspace_id is None:
            if self._active_request_id == request_id:
                workspace_id = self._active_workspace_id
            else:
                owners = [ws for ws, rid in self._queued_waiters if rid == request_id]
                if len(owners) != 1:
                    return False
                workspace_id = owners[0]
        waiter = self._queued_waiters.get((workspace_id, request_id))
        if waiter is not None:
            acquisition, cancelled = waiter
            cancelled.set()
            acquisition.cancel()
            event("cancel", request_id=request_id, phase="queued")
            return True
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
            event("cancel", request_id=request_id, phase="running")
        return sent

    def _record_final_stats(self, stats: dict[str, Any], prompt_fallback: int) -> None:
        with self._state_lock:
            record_final_stats(self.metrics, stats, prompt_fallback)

    def waiting_snapshots(self, workspace_id: str | None) -> list[dict[str, Any]]:
        if not self._mux:
            return []
        now = time.perf_counter()
        return [
            {
                "request_id": turn.key[1],
                "endpoint": turn.meta["endpoint"],
                "prompt_tokens": turn.meta["prompt_tokens"],
                "wait_ms": round(max(0, now - turn.queued_at) * 1000, 2),
            }
            for turn in self._mux.waiting.copy().values()
            if workspace_id is None or turn.key[0] == workspace_id
        ]

    def active_snapshots(self) -> list[dict[str, Any]]:
        if self._mux:
            return [self._snapshot(t.meta.copy()) for t in self._mux.active.copy().values()]
        active = self.active_request_snapshot()
        return [active] if active else []

    def active_request_snapshot(self) -> dict[str, Any] | None:
        if self._mux:
            return next(iter(self.active_snapshots()), None)
        with self._state_lock:
            meta = dict(self._active_request_meta) if self._active_request_meta is not None else None
        if meta is None:
            return None
        return self._snapshot(meta)

    @staticmethod
    def _snapshot(meta: dict[str, Any]) -> dict[str, Any]:
        now = time.perf_counter()
        elapsed_ms = max(0.0, (now - meta["started_at"]) * 1000.0)
        gen = int(meta["generated_tokens"])
        first_tok_at = meta.get("first_token_at")
        live_ttft_ms = (
            (first_tok_at - meta["started_at"]) * 1000.0
            if first_tok_at is not None
            else None
        )
        live_tok_s = 0.0
        if first_tok_at is not None and gen > 1:
            decode_s = max(1e-6, now - first_tok_at)
            live_tok_s = (gen - 1) / decode_s
        return {
            **{k: meta[k] for k in ("slot", "dflash_active") if k in meta},
            "request_id": meta["request_id"],
            "endpoint": meta["endpoint"],
            "session_id": meta["session_id"],
            "workspace_id": meta["workspace_id"],
            "model": meta["model"],
            "phase": meta["phase"],
            "prompt_tokens": int(meta["prompt_tokens"]),
            "generated_tokens": gen,
            "elapsed_ms": round(elapsed_ms, 2),
            "live_ttft_ms": round(live_ttft_ms, 2) if live_ttft_ms is not None else None,
            "live_tok_s": round(live_tok_s, 2),
        }

    def _record_request_entry(self, **kwargs: Any) -> None:
        entry = build_request_entry(**kwargs)
        with self._state_lock:
            self.recent_requests.appendleft(entry)
            active = dict(self._active_request_meta) if self._active_request_meta is not None else None
        # Do not log raw IPC payloads, token IDs, user content or credentials.
        stats = kwargs.get("stats") or {}
        fields = {k: v for k, v in entry.items() if k not in ("timestamp", "error_message")}
        for key in (
            "json_encode_ms", "pipe_write_ms", "cold_start_ms", "graph_captures",
            "graph_replays", "launches_per_decode_step", "peak_vram_mib", "decode_ms",
            "cache_bytes", "vram_cache_bytes", "evictions", "dflash_cycles",
            "target_graph_replays", "packed_draft_heads",
            "target_passes_b1", "target_passes_b2", "target_passes_b3",
            "dflash_accept_rate", "dflash_mean_tokens_per_cycle",
        ):
            if key in stats:
                fields[key] = stats[key]
        if active and active["request_id"] == entry["request_id"]:
            fields["engine_wall_ms"] = round((time.perf_counter() - active["started_at"]) * 1000, 3)
        event(
            "request_end",
            level=logging.ERROR if entry["status"] == "error" else logging.INFO,
            **fields,
        )

    def recent_requests_snapshot(
        self, limit: int | None = None, workspace_id: str | None = None
    ) -> list[dict[str, Any]]:
        with self._state_lock:
            entries = [dict(entry) for entry in self.recent_requests]
        if workspace_id is not None:
            entries = [e for e in entries if e.get("workspace_id") == workspace_id]
        if limit is not None:
            entries = entries[:limit]
        return entries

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
            event("engine_stop", level=logging.WARNING, pid=proc.pid, returncode=proc.returncode, forced=True)
            self._close_pipes(proc)

    async def stream_generate(
        self,
        *,
        ids: list[int],
        rgb: bytes = b"",
        max_tokens: int,
        temp: float,
        top_k: int,
        top_p: float,
        seed: int,
        request_id: str,
        session_id: str,
        workspace_id: str,
        is_disconnected: Callable[[], asyncio.Future[bool]] | None = None,
        tokenizer_ms: float = 0.0,
        endpoint: str = "internal",
        model_name: str = "",
        text_stops: bool = False,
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

        if self._mux:
            stream = self._mux.stream(payload, rgb, tokenizer_ms, endpoint, model_name, is_disconnected)
            async with contextlib.aclosing(stream):
                async for item in stream:
                    yield item
            return

        token_consumed = asyncio.Event()
        if text_stops and (self.config.assistant or self.config.prompt_lookup):
            payload["token_ack"] = True
        # Keep rgb bytes separate; hex-encode in the worker thread just
        # before json.dumps so a large frame never blocks this coroutine.
        _rgb_bytes = rgb
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue[tuple[str, Any] | None] = asyncio.Queue()
        client_cancelled = threading.Event()
        queued_at = time.perf_counter()
        key = (workspace_id, request_id)
        if key in self._queued_waiters or key == (self._active_workspace_id, self._active_request_id):
            raise BackendError("duplicate request ID", code="duplicate_request_id")
        if len(self._queued_waiters) >= MAX_QUEUED_REQUESTS:
            raise BackendError("gateway queue is full", code="queue_full")
        self.metrics.requests_total += 1
        acquisition = asyncio.create_task(self._lock.acquire())
        self._queued_waiters[key] = (acquisition, client_cancelled)
        event("queued", request_id=request_id, endpoint=endpoint, prompt_tokens=len(ids),
              queued=len(self._queued_waiters), tokenizer_ms=round(tokenizer_ms, 3))

        async def _runner() -> None:
            acquired = False
            recorded = False
            proc_started = False
            protocol_synced = True
            queue_ms = 0.0
            streamed_tokens = 0
            try:
                try:
                    acquired = await acquisition
                except asyncio.CancelledError:
                    if not client_cancelled.is_set():
                        raise
                # Re-check after the await (and after a swallowed
                # CancelledError): the acquisition may have completed even
                # though awaiting it raised, so finally must release.
                if acquisition.done() and not acquisition.cancelled() and acquisition.exception() is None:
                    acquired = bool(acquisition.result())
                self._queued_waiters.pop(key, None)
                queue_ms = (time.perf_counter() - queued_at) * 1000
                if client_cancelled.is_set():
                    self.metrics.requests_cancelled += 1
                    self._record_request_entry(
                        request_id=request_id,
                        endpoint=endpoint,
                        session_id=session_id,
                        workspace_id=workspace_id,
                        model=model_name,
                        status="cancelled",
                        prompt_tokens=len(ids),
                        queue_ms=queue_ms,
                        tokenizer_ms=tokenizer_ms,
                    )
                    recorded = True
                    out_q.put_nowait(("final", GenerationResult(
                        request_id, [], {"generated_tokens": 0}, cancelled=True)))
                    return

                self._active_runner = asyncio.current_task()
                await asyncio.to_thread(self.start)
                if client_cancelled.is_set():
                    self.metrics.requests_cancelled += 1
                    self._record_request_entry(
                        request_id=request_id,
                        endpoint=endpoint,
                        session_id=session_id,
                        workspace_id=workspace_id,
                        model=model_name,
                        status="cancelled",
                        prompt_tokens=len(ids),
                        queue_ms=queue_ms,
                        tokenizer_ms=tokenizer_ms,
                    )
                    recorded = True
                    out_q.put_nowait(("final", GenerationResult(
                        request_id, [], {"generated_tokens": 0}, cancelled=True)))
                    return
                with self._proc_lock:
                    proc = self._proc
                if proc is None or proc.stdin is None or proc.stdout is None:
                    raise BackendError("muse-run --serve failed to start")
                tracing = self.config.tracing()
                proc_started = True
                if tracing:
                    payload["trace_layers"] = True
                event("request_start", request_id=request_id, pid=proc.pid,
                      queue_ms=round(queue_ms, 3), max_tokens=max_tokens, trace=tracing,
                      temperature=temp, top_k=top_k, top_p=top_p, seed=seed, image=bool(rgb))
                self._active_request_id = request_id
                self._active_workspace_id = workspace_id
                self._cancel_sent_for = None
                self._active_token_ack = bool(payload.get("token_ack"))
                self._stop_ack_for = None
                self._active_client_cancelled = client_cancelled
                self._active_token_consumed = token_consumed
                with self._state_lock:
                    self._active_request_meta = {
                        "request_id": request_id,
                        "endpoint": endpoint,
                        "session_id": session_id,
                        "workspace_id": workspace_id,
                        "model": model_name,
                        "phase": "prefilling",
                        "prompt_tokens": len(ids),
                        "generated_tokens": 0,
                        "started_at": time.perf_counter(),
                        "first_token_at": None,
                    }

                try:
                    def _encode_request() -> tuple[str, float]:
                        # Encode (including deferred rgb hex) before any pipe
                        # write, so a ValueError here leaves protocol_synced.
                        start = time.perf_counter()
                        if _rgb_bytes:
                            payload["rgb_frames"] = _rgb_bytes.hex()
                        line = json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
                        return line, (time.perf_counter() - start) * 1000

                    try:
                        line, encode_ms = await asyncio.to_thread(_encode_request)
                    except (ValueError, TypeError) as exc:
                        raise BackendError(
                            f"failed encoding request for muse-run --serve: {exc}"
                        ) from exc
                    protocol_synced = False
                    raw_q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

                    def _reader() -> None:
                        assert proc.stdout is not None
                        try:
                            while True:
                                line2 = proc.stdout.readline()
                                if not line2:
                                    loop.call_soon_threadsafe(
                                        raw_q.put_nowait, ("eof", None)
                                    )
                                    return
                                stripped = line2.strip()
                                if not stripped.startswith("{"):
                                    if stripped:
                                        event("unexpected_stdout", level=logging.WARNING, pid=proc.pid)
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
                    self._reader_thread = reader
                    reader.start()

                    def _write_request() -> float:
                        start = time.perf_counter()
                        assert proc.stdin is not None
                        proc.stdin.write(line)
                        proc.stdin.flush()
                        return (time.perf_counter() - start) * 1000

                    try:
                        write_ms = await asyncio.to_thread(_write_request)
                    except OSError as exc:
                        await asyncio.to_thread(self._force_kill_unlocked)
                        protocol_synced = True
                        raise BackendError(
                            f"failed writing to muse-run --serve: {exc}"
                        ) from exc
                except BackendError:
                    raise

                cancel_deadline: float | None = None
                while True:
                    if (
                        client_cancelled.is_set() or self._cancel_sent_for == request_id
                    ) and cancel_deadline is None:
                        if self._stop_ack_for != request_id:
                            self.cancel_request(request_id, workspace_id)
                        cancel_deadline = (
                            time.monotonic() + self.config.cancel_timeout_s
                        )

                    timeout: float | None = None
                    if cancel_deadline is not None:
                        timeout = max(0.0, cancel_deadline - time.monotonic())

                    try:
                        kind, val = raw_q.get_nowait()
                    except asyncio.QueueEmpty:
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
                            await asyncio.to_thread(self._force_kill_unlocked)
                            protocol_synced = True
                            self.metrics.requests_cancelled += 1
                            self._record_request_entry(
                                request_id=request_id,
                                endpoint=endpoint,
                                session_id=session_id,
                                workspace_id=workspace_id,
                                model=model_name,
                                status="cancelled",
                                prompt_tokens=len(ids),
                                queue_ms=queue_ms,
                                tokenizer_ms=tokenizer_ms,
                                error_message="timed out cancelling muse-run --serve",
                            )
                            recorded = True
                            out_q.put_nowait(
                                (
                                    "error",
                                    BackendError("timed out cancelling muse-run --serve"),
                                )
                            )
                            return

                    if kind == "eof":
                        await asyncio.to_thread(self._force_kill_unlocked)
                        protocol_synced = True
                        msg = "muse-run --serve exited unexpectedly"
                        raise BackendError(msg)
                    if kind == "error":
                        await asyncio.to_thread(self._force_kill_unlocked)
                        protocol_synced = True
                        raise BackendError(str(val))

                    obj = val
                    obj_req_id = obj.get("request_id")
                    if "error" in obj:
                        if obj_req_id == request_id:
                            protocol_synced = True
                        if (
                            client_cancelled.is_set()
                            or self._cancel_sent_for == request_id
                        ):
                            stop_reason = self._stop_reason_for.pop(key, None)
                            is_stop_seq = stop_reason == "stop_sequence"
                            if is_stop_seq:
                                obj.setdefault("generated_tokens", streamed_tokens)
                                self._record_final_stats(obj, prompt_fallback=len(ids))
                                self.metrics.requests_succeeded += 1
                            else:
                                self.metrics.requests_cancelled += 1
                            self._record_request_entry(
                                request_id=request_id,
                                endpoint=endpoint,
                                session_id=session_id,
                                workspace_id=workspace_id,
                                model=model_name,
                                status="completed" if is_stop_seq else "cancelled",
                                prompt_tokens=len(ids),
                                queue_ms=queue_ms,
                                tokenizer_ms=tokenizer_ms,
                                stats=obj,
                            )
                            recorded = True
                            out_q.put_nowait(
                                (
                                    "final",
                                    GenerationResult(
                                        request_id=request_id,
                                        out_ids=[],
                                        stats=obj,
                                        cancelled=not is_stop_seq,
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
                        protocol_synced = True
                        # Publish both timings with the same completed request.
                        with self._state_lock:
                            self.tokenizer_ms = tokenizer_ms
                            self.queue_ms = queue_ms
                            self.suffix_ms = obj.get("suffix_ms", 0.0)
                        obj["json_encode_ms"] = encode_ms
                        obj["pipe_write_ms"] = write_ms
                        if "generated_tokens" not in obj:
                            obj["generated_tokens"] = streamed_tokens
                        self._record_final_stats(obj, prompt_fallback=len(ids))
                        stop_reason = self._stop_reason_for.pop(key, None)
                        is_stop_seq = stop_reason == "stop_sequence"
                        was_cancelled = (
                            not is_stop_seq
                            and (
                                client_cancelled.is_set()
                                or self._cancel_sent_for == request_id
                            )
                        )
                        if was_cancelled:
                            self.metrics.requests_cancelled += 1
                        else:
                            self.metrics.requests_succeeded += 1
                        self._record_request_entry(
                            request_id=request_id,
                            endpoint=endpoint,
                            session_id=session_id,
                            workspace_id=workspace_id,
                            model=model_name,
                            status="cancelled" if was_cancelled else "completed",
                            prompt_tokens=len(ids),
                            queue_ms=queue_ms,
                            tokenizer_ms=tokenizer_ms,
                            stats=obj,
                        )
                        recorded = True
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
                        streamed_tokens += 1
                        if obj_req_id is not None and obj_req_id != request_id:
                            raise BackendError(
                                f"mismatched token request_id: expected {request_id}, got {obj_req_id}"
                            )
                        with self._state_lock:
                            is_first = False
                            first_at = None
                            if self._active_request_meta is not None:
                                if self._active_request_meta["first_token_at"] is None:
                                    self._active_request_meta["first_token_at"] = time.perf_counter()
                                    self._active_request_meta["phase"] = "decoding"
                                    is_first = True
                                    first_at = self._active_request_meta["first_token_at"]
                                self._active_request_meta["generated_tokens"] += 1
                        if is_first:
                            event("first_token", request_id=request_id,
                                  elapsed_ms=round((first_at - queued_at) * 1000, 3))
                        token_consumed.clear()
                        if not client_cancelled.is_set():
                            out_q.put_nowait(("token", int(obj["token"])))
                        if obj.get("ack") and payload.get("token_ack"):
                            ack_deadline = time.monotonic() + self.config.ack_timeout_s
                            while not client_cancelled.is_set() and self._cancel_sent_for != request_id:
                                if time.monotonic() >= ack_deadline:
                                    client_cancelled.set()
                                    break
                                try:
                                    await asyncio.wait_for(token_consumed.wait(), timeout=0.2)
                                    break
                                except TimeoutError:
                                    continue
                            def _ack_write() -> None:
                                try:
                                    assert proc.stdin is not None
                                    if self._cancel_sent_for == request_id:
                                        return
                                    stop = client_cancelled.is_set() or self._stop_ack_for == request_id
                                    proc.stdin.write("stop\n" if stop else "next\n")
                                    proc.stdin.flush()
                                except (OSError, ValueError):
                                    pass
                            await asyncio.to_thread(_ack_write)
            except BackendError as exc:
                self.metrics.requests_failed += 1
                event("request_error", level=logging.ERROR, request_id=request_id,
                      error_type=type(exc).__name__, message=str(exc)[:512])
                if not recorded:
                    self._record_request_entry(
                        request_id=request_id,
                        endpoint=endpoint,
                        session_id=session_id,
                        workspace_id=workspace_id,
                        model=model_name,
                        status="error",
                        prompt_tokens=len(ids),
                        queue_ms=queue_ms,
                        tokenizer_ms=tokenizer_ms,
                        error_message=str(exc),
                    )
                    recorded = True
                out_q.put_nowait(("error", exc))
            except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
                self.metrics.requests_failed += 1
                event("request_error", level=logging.ERROR, request_id=request_id,
                      error_type=type(exc).__name__, message=str(exc)[:512])
                if not recorded:
                    self._record_request_entry(
                        request_id=request_id,
                        endpoint=endpoint,
                        session_id=session_id,
                        workspace_id=workspace_id,
                        model=model_name,
                        status="error",
                        prompt_tokens=len(ids),
                        queue_ms=queue_ms,
                        tokenizer_ms=tokenizer_ms,
                        error_message=str(exc),
                    )
                    recorded = True
                out_q.put_nowait(("error", BackendError(str(exc))))
            finally:
                self._queued_waiters.pop(key, None)
                self._stop_reason_for.pop(key, None)
                if acquired:
                    if proc_started and not protocol_synced:
                        await asyncio.to_thread(self._force_kill_unlocked)
                    self._cancel_sent_for = None
                    self._active_token_ack = False
                    self._stop_ack_for = None
                    self._active_client_cancelled = None
                    self._active_token_consumed = None
                    self._active_runner = None
                    with self._state_lock:
                        self._active_request_id = None
                        self._active_workspace_id = None
                        self._active_request_meta = None
                    self._lock.release()
                out_q.put_nowait(None)

        runner_task = asyncio.create_task(_runner())
        self._bg_tasks.add(runner_task)
        runner_task.add_done_callback(self._bg_tasks.discard)
        last_disc_check = time.monotonic()
        try:
            while True:
                now = time.monotonic()
                if is_disconnected and (now - last_disc_check) >= 0.2:
                    last_disc_check = now
                    if await is_disconnected():
                        client_cancelled.set()
                        if self._active_runner is runner_task:
                            self.cancel_request(request_id, workspace_id)
                        return
                try:
                    item = out_q.get_nowait()
                except asyncio.QueueEmpty:
                    try:
                        item = await asyncio.wait_for(out_q.get(), timeout=0.2)
                    except TimeoutError:
                        last_disc_check = time.monotonic()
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
                if kind == "token":
                    token_consumed.set()
        except (asyncio.CancelledError, GeneratorExit):
            client_cancelled.set()
            if self._active_runner is runner_task:
                self.cancel_request(request_id, workspace_id)
            raise
        finally:
            if not runner_task.done() and not acquisition.done():
                client_cancelled.set()
                acquisition.cancel()
            elif not runner_task.done() and client_cancelled.is_set():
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
        busy = self.has_active_request()
        result = build_health(
            config=self.config,
            metrics=self.metrics,
            alive=alive,
            pid=pid,
            busy=busy,
            queued=len(self._mux.waiting if self._mux else self._queued_waiters),
            responses_in_ram=responses_in_ram,
        )
        if self._mux:
            result["engine"].update(batch_slots=self.config.batch_slots, active_slots=self.active_count())
        return result

    def metrics_dict(self, responses_in_ram: int) -> dict[str, Any]:
        with self._state_lock:
            active = self._active_request_id is not None
            tokenizer_ms = self.tokenizer_ms
            queue_ms = self.queue_ms
            suffix_ms = self.suffix_ms
        result = build_metrics_dict(
            config=self.config,
            metrics=self.metrics,
            alive=self.is_alive(),
            active=active,
            queued=len(self._mux.waiting if self._mux else self._queued_waiters),
            tokenizer_ms=tokenizer_ms,
            queue_ms=queue_ms,
            suffix_ms=suffix_ms,
            responses_in_ram=responses_in_ram,
        )

        if self._mux:
            snapshots = self.active_snapshots()
            result.update(self._mux.last.copy())
            result.update(
                active_requests=len(snapshots), active_slots=len(snapshots),
                batch_slots=self.config.batch_slots,
                total_decode_tok_s=round(sum(s["live_tok_s"] for s in snapshots), 2),
                dflash_acceptance_ratio=self.metrics.last_dflash_accept_rate,
            )
            result["dflash_active_slots"] = sum(bool(s.get("dflash_active")) for s in snapshots)
            if not snapshots:
                result.update(batch_size=0, active_kv_bytes=0)
        return result

    def metrics_prometheus(self, responses_in_ram: int) -> str:
        return format_metrics_prometheus(
            self.metrics_dict(responses_in_ram), self.metrics
        )
