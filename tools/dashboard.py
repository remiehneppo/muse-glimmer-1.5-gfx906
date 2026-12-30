"""Cached MI50 sysfs telemetry sampler and rolling time-series for the gateway dashboard."""

from __future__ import annotations

import collections
import threading
import time
from pathlib import Path
from typing import Any

from .serve_backend import GenerationBackend

DEFAULT_DASHBOARD_HTML_PATH = Path(__file__).with_name("dashboard.html")
_DASHBOARD_HTML_CACHE: dict[Path, tuple[int, str]] = {}
_DASHBOARD_CACHE_LOCK = threading.Lock()


def read_dashboard_html(path: Path = DEFAULT_DASHBOARD_HTML_PATH) -> str | None:
    try:
        st = path.stat()
    except OSError:
        return None
    mtime_ns = st.st_mtime_ns
    with _DASHBOARD_CACHE_LOCK:
        cached = _DASHBOARD_HTML_CACHE.get(path)
        if cached is not None and cached[0] == mtime_ns:
            return cached[1]
        content = path.read_text(encoding="utf-8")
        _DASHBOARD_HTML_CACHE[path] = (mtime_ns, content)
        return content


class DashboardTelemetry:
    """Cached MI50 sysfs telemetry sampler and rolling time-series for the dashboard."""

    def __init__(
        self,
        *,
        sysfs_cache_s: float = 0.4,
        sample_interval_s: float = 0.8,
        max_points: int = 180,
    ) -> None:
        self._sysfs_cache_s = sysfs_cache_s
        self._sample_interval_s = sample_interval_s
        self._gpu_dev: Path | None = None
        self._gpu_probe_done = False
        self._gpu_cached: dict[str, Any] = {"available": False}
        self._gpu_cached_at = 0.0
        self._timeseries: collections.deque[dict[str, Any]] = collections.deque(
            maxlen=max_points
        )
        self._last_point_at = 0.0
        self._lock = threading.Lock()

    def _sample_gpu(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            if (
                self._gpu_probe_done
                and (now - self._gpu_cached_at) < self._sysfs_cache_s
            ):
                return self._gpu_cached
            try:
                from . import mi50_telemetry

                if not self._gpu_probe_done:
                    try:
                        self._gpu_dev = mi50_telemetry.find_mi50_card()
                        self._gpu_probe_done = True
                    except FileNotFoundError:
                        self._gpu_dev = None
                        self._gpu_probe_done = True
                if self._gpu_dev is None:
                    self._gpu_cached = {"available": False}
                else:
                    dev = self._gpu_dev
                    snap = mi50_telemetry.sample_device(dev)
                    sclk_tbl, sclk_act = mi50_telemetry.parse_dpm_table(
                        mi50_telemetry._read_text(dev / "pp_dpm_sclk")
                    )
                    mclk_tbl, mclk_act = mi50_telemetry.parse_dpm_table(
                        mi50_telemetry._read_text(dev / "pp_dpm_mclk")
                    )
                    fclk_tbl, fclk_act = mi50_telemetry.parse_dpm_table(
                        mi50_telemetry._read_text(dev / "pp_dpm_fclk")
                    )
                    ecc = mi50_telemetry.read_ras_snapshot(dev)
                    ecc_available = mi50_telemetry.ecc_complete(ecc)
                    ecc_clean = mi50_telemetry.ecc_clean(ecc)
                    self._gpu_cached = {
                        "available": True,
                        "device_path": str(dev),
                        "vbios_version": mi50_telemetry._read_text(
                            dev / "vbios_version"
                        ),
                        "sclk_mhz": snap.get("sclk_mhz")
                        if snap.get("sclk_mhz") is not None
                        else sclk_act,
                        "mclk_mhz": snap.get("mclk_mhz")
                        if snap.get("mclk_mhz") is not None
                        else mclk_act,
                        "fclk_mhz": snap.get("fclk_mhz")
                        if snap.get("fclk_mhz") is not None
                        else fclk_act,
                        "power_w": snap.get("power_w"),
                        "power_cap_w": snap.get("power_cap_w") or 178.0,
                        "power_source": snap.get("power_source"),
                        "vddgfx_mv": snap.get("vddgfx_mv"),
                        "temps_c": snap.get("temps_c") or {},
                        "gpu_busy_pct": snap.get("gpu_busy_pct"),
                        "mem_busy_pct": snap.get("mem_busy_pct"),
                        "dpm_tables": {
                            "sclk": sclk_tbl,
                            "mclk": mclk_tbl,
                            "fclk": fclk_tbl,
                        },
                        "ecc": ecc,
                        "ecc_available": ecc_available,
                        "ecc_clean": ecc_clean,
                    }
            except Exception:  # pragma: no cover - defensive sysfs guard
                self._gpu_cached = {"available": False, "error": "telemetry unavailable"}
            self._gpu_cached_at = now
            return self._gpu_cached

    def snapshot(
        self,
        backend: GenerationBackend,
        responses_in_ram: int,
        model_name: str,
        *,
        workspace_id: str | None = None,
    ) -> dict[str, Any]:
        gpu = self._sample_gpu()
        metrics = backend.metrics_dict(responses_in_ram)
        prompt_total = int(metrics.get("prompt_tokens_total", 0))
        hit_total = int(metrics.get("prefill_cache_hit_tokens_total", 0))
        metrics["cache_hit_ratio"] = (
            round(hit_total / prompt_total, 4) if prompt_total > 0 else 0.0
        )
        batch_slots = metrics.get("batch_slots", 1)
        slots = {}
        if batch_slots > 1:
            active = [
                snap for snap in backend.active_snapshots()
                if workspace_id is None or snap["workspace_id"] == workspace_id
            ]
            slots["active_slots"] = active
            slots["waiting_requests"] = backend.waiting_snapshots(workspace_id)
            metrics["queued_requests"] = len(slots["waiting_requests"])
        else:
            current = backend.active_request_snapshot()
            active = [current] if current and (
                workspace_id is None or current["workspace_id"] == workspace_id
            ) else []

        # Derive cards, counts and chart points from the same set of requests.
        slot_tok_s = [0.0] * batch_slots
        for snap in active:
            index = snap.get("slot", 0 if batch_slots == 1 else None)
            if index is not None and 0 <= index < batch_slots:
                slot_tok_s[index] = snap["live_tok_s"]
        total_decode_tok_s = round(sum(slot_tok_s), 2)
        metrics.update(active_requests=len(active), total_decode_tok_s=total_decode_tok_s)
        if batch_slots > 1:
            metrics["active_slots"] = len(active)
        now_mono = time.monotonic()
        now_epoch = time.time()
        with self._lock:
            if (now_mono - self._last_point_at) >= self._sample_interval_s:
                temps = gpu.get("temps_c") or {}
                self._timeseries.append(
                    {
                        "ts": now_epoch,
                        "decode_tok_s": float(metrics.get("decode_tok_s", 0.0)),
                        "total_decode_tok_s": total_decode_tok_s,
                        "slot_tok_s": slot_tok_s,
                        "prefill_tok_s": float(metrics.get("prefill_tok_s", 0.0)),
                        "ttft_ms": float(metrics.get("ttft_ms", 0.0)),
                        "gpu_busy_pct": gpu.get("gpu_busy_pct"),
                        "mem_busy_pct": gpu.get("mem_busy_pct"),
                        "power_w": gpu.get("power_w"),
                        "sclk_mhz": gpu.get("sclk_mhz"),
                        "junction_c": temps.get("junction"),
                        "peak_vram_mib": int(metrics.get("peak_vram_mib", 0)),
                        "l1_cache_mib": round(
                            int(metrics.get("vram_cache_bytes", 0)) / (1024 * 1024), 2
                        ),
                        "l2_cache_mib": round(
                            int(metrics.get("cache_bytes", 0)) / (1024 * 1024), 2
                        ),
                        "active_requests": int(metrics.get("active_requests", 0)),
                    }
                )
                self._last_point_at = now_mono
            series = list(self._timeseries)
        if hasattr(backend, "recent_requests_snapshot"):
            recent = backend.recent_requests_snapshot(
                limit=50, workspace_id=workspace_id
            )
        else:
            raw_recent = list(backend.recent_requests)
            if workspace_id is not None:
                raw_recent = [
                    r for r in raw_recent if r.get("workspace_id") == workspace_id
                ]
            recent = raw_recent[:50]
        return {
            **slots,
            "ts": now_epoch,
            "model_name": model_name,
            "health": backend.health(responses_in_ram),
            "metrics": metrics,
            "active_request": active[0] if active else None,
            "recent_requests": recent,
            "gpu": gpu,
            "timeseries": series,
        }
