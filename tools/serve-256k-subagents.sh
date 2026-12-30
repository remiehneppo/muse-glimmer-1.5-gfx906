#!/usr/bin/env bash
# Optimized MI50 32 GiB inference launcher for 256K max context and 3 cached subagent
# sessions with automatic L1 HBM2 -> L2 Host RAM demotion/promotion.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Hard invariant: never spoof gfx version on native MI50 (gfx906).
unset HSA_OVERRIDE_GFX_VERSION

# --- Tunable defaults sized for MI50 32 GiB HBM2 + 64 GiB Host DDR4 RAM ---
HOST="${MUSE_HOST:-tailscale}"
PORT="${MUSE_PORT:-8000}"
BINARY="${MUSE_BINARY:-build-native-hip/muse-run}"
PYTHON_BIN="${MUSE_PYTHON:-.venv/bin/python}"
MODEL_DIR=$(python3 tools/model_dir.py)
MODEL="${MUSE_MODEL:-$MODEL_DIR/glimmer-target.mi50}"
ASSISTANT="${MUSE_ASSISTANT:-$MODEL_DIR/glimmer-assistant.mi50}"
VISION="${MUSE_VISION:-$MODEL_DIR/glimmer-vision.mi50}"
# Best tool PPL in docs/results/p8-04-lora-eval-mi50.json at strength 0.75.
ADAPTER="${MUSE_ADAPTER:-mrfakename}"
ADAPTER_STRENGTH="${MUSE_ADAPTER_STRENGTH:-0.75}"
ADAPTERS_DIR="${MUSE_ADAPTERS_DIR:-$MODEL_DIR/adapters}"

TEMP="${MUSE_TEMP:-1.0}"
TOP_K="${MUSE_TOP_K:-64}"
TOP_P="${MUSE_TOP_P:-0.95}"
SEED="${MUSE_SEED:-906}"
CAPACITY="${MUSE_CAPACITY:-262144}"                   # 256K tokens
CHUNK="${MUSE_CHUNK:-512}"                            # Optimal FA2 TileK=64 + 64x64 GEMM
MAX_TOKENS="${MUSE_MAX_TOKENS:-2048}"                 # Default per-turn generation cap
MAX_SESSIONS="${MUSE_MAX_SESSIONS:-3}"                # 3 cached subagent KV sessions
KV_CACHE_VRAM_MIB="${MUSE_KV_CACHE_VRAM_MIB:-auto}"   # Auto up to 10240 MiB L1 HBM2
KV_CACHE_VRAM_CAP_MIB=10240                           # Maximum snapshot cache budget
KV_CACHE_RAM_MIB="${MUSE_KV_CACHE_RAM_MIB:-24576}"    # 24 GiB L2 Host RAM (2 GiB pinned + pageable)
KV_CACHE_BLOCK_TOKENS=512                             # Aligned with --chunk for Radix sharing
KV_CACHE_CHECKPOINT_TOKENS="${MUSE_KV_CHECKPOINT_TOKENS:-32768}"
KV_CACHE_MIN_TOKENS=512
SPEC_DRAFT_SAMPLING="${MUSE_SPEC_DRAFT_SAMPLING:-off}"
DRAFT_BLOCK="${MUSE_DRAFT_BLOCK:-adaptive}"

USE_ASSISTANT=1
USE_VISION=1
TAIL_CHECKPOINT=0
ALLOW_ANONYMOUS=""
API_KEYS_FILE="${MUSE_API_KEYS_FILE:-}"
CORS_ORIGINS=()
LOG_FILE="${MUSE_LOG_FILE:-.local/logs/inference.jsonl}"
LOG_LEVEL="${MUSE_LOG_LEVEL:-info}"
TRACE_FLAG="${MUSE_TRACE_FLAG:-.local/trace.enabled}"
TRACE="${MUSE_TRACE:-0}"
DRY_RUN=0
SKIP_ECC_CHECK=0

usage() {
    cat <<'EOF'
Usage: tools/serve-256k-subagents.sh [options]

Optimized MI50 32 GiB gateway preset:
  - Max context: 256K (262144 tokens, grouped W4A8 + Global Q4 KV + adaptive split-K)
  - Multi-session: 3 cached subagent sessions (--kv-cache-max-sessions 3)
  - Tiered KV cache: L1 HBM2 VRAM (auto up to 10 GiB) -> L2 Host DDR4 RAM (24 GiB)
    * Automatic LRU demotion to RAM when VRAM fills, and on-demand reload to VRAM.
    * Use distinct X-Session-Id / prompt_cache_key values for prefix reuse.

Options:
  --host HOST                  Bind address (default: tailscale, resolves local IPv4)
  --port PORT                  Bind port (default: 8000)
  --temp FLOAT                 Temperature (default: 1.0, use 0 for greedy DFlash-2)
  --top-k N                    Top-k (default: 64)
  --top-p FLOAT                Top-p (default: 0.95)
  --seed N                     Sampling seed (default: 906)
  --no-vision                  Disable image input
  --max-tokens N               Default max generated tokens per turn (default: 2048)
  --max-sessions N             Concurrent parked sessions (default: 3)
  --vram-mib N|auto            L1 HBM2 cache budget in MiB (default: auto, cap 10240)
  --ram-mib N                  L2 Host RAM cache budget in MiB (default: 24576)
  --checkpoint-tokens N        Intermediate checkpoint interval (default: 32768)
  --tail-checkpoint            Also save checkpoint immediately before final prefill chunk
  --no-assistant               Disable DFlash-2 W4A16 drafter (frees ~1.85 GiB VRAM)
  --spec-draft-sampling off|greedy|probabilistic|auto  Sampled DFlash-2 (default: off)
  --draft-block adaptive|16|8|4  DFlash-2 block mode (default: adaptive)
  --adapter NAME               LoRA adapter: meepen|AtomicChat|mrfakename (default: mrfakename)
  --adapter-strength FLOAT     LoRA strength (default: 0.75)
  --no-lora                    Disable LoRA adapter
  --api-keys-file PATH         Require API keys from a JSON key -> workspace mapping
  --allow-anonymous            Allow anonymous access (default only on loopback without keys)
  --cors-origin ORIGIN         Allowed CORS origin (repeatable; disabled by default)
  --skip-ecc-check             Skip pre-flight RAS ECC sysfs check
  --trace                      Time every layer, bypassing HIP Graph for all requests
  --trace-flag PATH            Trace while file exists (default: .local/trace.enabled)
  --log-file PATH              Rotating JSONL (default: .local/logs/inference.jsonl)
  --log-level LEVEL            debug, info (default), warning or error
  --dry-run                    Print computed budgets and command without starting server
  -h, --help                   Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --host) HOST="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --temp) TEMP="$2"; shift 2 ;;
        --top-k) TOP_K="$2"; shift 2 ;;
        --top-p) TOP_P="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --no-vision) USE_VISION=0; shift ;;
        --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
        --max-sessions) MAX_SESSIONS="$2"; shift 2 ;;
        --vram-mib) KV_CACHE_VRAM_MIB="$2"; shift 2 ;;
        --ram-mib) KV_CACHE_RAM_MIB="$2"; shift 2 ;;
        --checkpoint-tokens) KV_CACHE_CHECKPOINT_TOKENS="$2"; shift 2 ;;
        --tail-checkpoint) TAIL_CHECKPOINT=1; shift ;;
        --no-assistant) USE_ASSISTANT=0; shift ;;
        --spec-draft-sampling) SPEC_DRAFT_SAMPLING="$2"; shift 2 ;;
        --draft-block) DRAFT_BLOCK="$2"; shift 2 ;;
        --adapter) ADAPTER="$2"; shift 2 ;;
        --adapter-strength) ADAPTER_STRENGTH="$2"; shift 2 ;;
        --no-lora) ADAPTER=""; shift ;;
        --api-keys-file) API_KEYS_FILE="$2"; shift 2 ;;
        --allow-anonymous) ALLOW_ANONYMOUS=1; shift ;;
        --cors-origin) CORS_ORIGINS+=("$2"); shift 2 ;;
        --skip-ecc-check) SKIP_ECC_CHECK=1; shift ;;
        --trace) TRACE=1; shift ;;
        --trace-flag) TRACE_FLAG="$2"; shift 2 ;;
        --log-file) LOG_FILE="$2"; shift 2 ;;
        --log-level) LOG_LEVEL="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ "$HOST" == "tailscale" ]]; then
    if ! HOST=$(tailscale ip -4) || [[ -z "$HOST" ]]; then
        echo "ERROR: Tailscale IPv4 unavailable. Connect Tailscale or use --host 127.0.0.1." >&2
        exit 1
    fi
fi

# --- Pre-flight file checks ---
require_file() {
    if [[ ! -e "$1" ]]; then
        echo "ERROR: missing required file: $1" >&2
        exit 1
    fi
}

require_file "$BINARY"
require_file "$PYTHON_BIN"
require_file "$MODEL"
if [[ "$USE_VISION" -eq 1 ]]; then
    require_file "$VISION"
fi
require_file "$MODEL_DIR/target/tokenizer.json"
require_file "$MODEL_DIR/target/chat_template.jinja"
if [[ "$USE_ASSISTANT" -eq 1 ]]; then
    require_file "$ASSISTANT"
fi
if [[ -n "$ADAPTER" ]]; then
    require_file "$ADAPTERS_DIR/$ADAPTER"
fi

# --- Pre-flight MI50 RAS ECC check (fail-closed) ---
if [[ "$SKIP_ECC_CHECK" -eq 0 ]]; then
    "$PYTHON_BIN" - <<'PY'
import sys
from tools.mi50_telemetry import inspect_device

snap = inspect_device()
if not snap.get("ecc_available", False) or not snap.get("ecc_clean", False):
    print(f"ERROR: MI50 RAS ECC check failed: {snap.get('ecc')}", file=sys.stderr)
    sys.exit(1)
print(
    f"[mi50] dev={snap.get('device_path')} power_cap={snap.get('power_cap_w')}W "
    f"temp_junc={snap.get('temps_c', {}).get('junction')}C ecc=clean"
)
PY
fi

# --- Estimate VRAM footprint for 256K Q4 and auto-size L1 HBM2 cache ---
# Base MI50 footprint at capacity=262144, chunk=512, kv-mode=q4:
#   target weights (13699) + local SWA (98) + global Q4 (1040) + scratch (1148)
#   + WorkspacePlan headroom (256) + KvTransfer DMA staging (256) + ROCm runtime margin (512)
BASE_VRAM_MIB=$((13699 + 98 + 1040 + 1148 + 256 + 256 + 512))
if [[ "$USE_VISION" -eq 1 ]]; then
    # Vision weights plus headroom for image processing.
    BASE_VRAM_MIB=$((BASE_VRAM_MIB + 2048))
fi
if [[ "$USE_ASSISTANT" -eq 1 ]]; then
    BASE_VRAM_MIB=$((BASE_VRAM_MIB + 1900))
fi
if [[ -n "$ADAPTER" ]]; then
    BASE_VRAM_MIB=$((BASE_VRAM_MIB + 64))
fi

read -r TOTAL_VRAM_MIB FREE_VRAM_MIB < <("$PYTHON_BIN" - <<'PY'
from tools.mi50_telemetry import find_mi50_card

dev = find_mi50_card()
total = int((dev / "mem_info_vram_total").read_text().strip()) >> 20
used = int((dev / "mem_info_vram_used").read_text().strip()) >> 20
free = max(0, total - used)
print(total, free)
PY
)

read -r TOTAL_RAM_MIB AVAIL_RAM_MIB < <(awk '/MemTotal:/ {t=int($2/1024)} /MemAvailable:/ {a=int($2/1024)} END {print t, a}' /proc/meminfo)

if [[ "$KV_CACHE_VRAM_MIB" == "auto" ]]; then
    if (( FREE_VRAM_MIB > BASE_VRAM_MIB )); then
        avail_for_l1=$(( FREE_VRAM_MIB - BASE_VRAM_MIB ))
        # Round down to 256 MiB boundary and cap at KV_CACHE_VRAM_CAP_MIB.
        avail_for_l1=$(( (avail_for_l1 / 256) * 256 ))
        if (( avail_for_l1 > KV_CACHE_VRAM_CAP_MIB )); then
            KV_CACHE_VRAM_MIB="$KV_CACHE_VRAM_CAP_MIB"
        else
            KV_CACHE_VRAM_MIB="$avail_for_l1"
        fi
    else
        KV_CACHE_VRAM_MIB=0
    fi
fi

TOTAL_NEEDED_VRAM_MIB=$((BASE_VRAM_MIB + KV_CACHE_VRAM_MIB))

# Clamp L2 RAM budget safely if host available RAM is lower than requested.
SAFE_RAM_CAP_MIB=$(( (AVAIL_RAM_MIB > 4096) ? (AVAIL_RAM_MIB - 4096) : 0 ))
if (( KV_CACHE_RAM_MIB > SAFE_RAM_CAP_MIB )); then
    echo "WARN: clamping L2 RAM cache from ${KV_CACHE_RAM_MIB} MiB to ${SAFE_RAM_CAP_MIB} MiB (available RAM: ${AVAIL_RAM_MIB} MiB)" >&2
    KV_CACHE_RAM_MIB="$SAFE_RAM_CAP_MIB"
fi

# --- Resolve authentication mode ---
AUTH_ARGS=()
if [[ -n "$API_KEYS_FILE" ]]; then
    require_file "$API_KEYS_FILE"
    AUTH_ARGS+=(--api-keys-file "$API_KEYS_FILE")
elif [[ -n "${MUSE_API_KEYS:-}" ]]; then
    : # server.py reads MUSE_API_KEYS from environment automatically
elif [[ "$ALLOW_ANONYMOUS" == "1" || "$HOST" == "127.0.0.1" || "$HOST" == "localhost" ]]; then
    AUTH_ARGS+=(--allow-anonymous)
else
    echo "ERROR: refusing to bind non-localhost ($HOST) without MUSE_API_KEYS, --api-keys-file, or explicit --allow-anonymous" >&2
    exit 1
fi

# --- Assemble server command ---
CMD=(
    "$PYTHON_BIN" -m tools.server
    --log-file "$LOG_FILE" --log-level "$LOG_LEVEL" --trace-flag "$TRACE_FLAG"
    --host "$HOST"
    --port "$PORT"
    --binary "$BINARY"
    --model "$MODEL"
    --mode grouped
    --kv-mode q4
    --capacity "$CAPACITY"
    --chunk "$CHUNK"
    --spec-draft-sampling "$SPEC_DRAFT_SAMPLING"
    --temp "$TEMP" --top-k "$TOP_K" --top-p "$TOP_P" --seed "$SEED"
    --max-tokens "$MAX_TOKENS"
    --adaptive-split-k
    --kv-cache-vram-mib "$KV_CACHE_VRAM_MIB"
    --kv-cache-ram-mib "$KV_CACHE_RAM_MIB"
    --kv-cache-max-sessions "$MAX_SESSIONS"
    --kv-cache-block-tokens "$KV_CACHE_BLOCK_TOKENS"
    --kv-cache-checkpoint-tokens "$KV_CACHE_CHECKPOINT_TOKENS"
    --kv-cache-min-tokens "$KV_CACHE_MIN_TOKENS"
    --kv-cache-compression native
    --warmup
)

if [[ "$TRACE" == 1 ]]; then
    CMD+=(--trace)
fi
if [[ "$USE_VISION" -eq 1 ]]; then
    CMD+=(--vision "$VISION")
fi
if [[ "$TAIL_CHECKPOINT" -eq 1 ]]; then
    CMD+=(--kv-cache-tail-checkpoint)
fi
if [[ "$USE_ASSISTANT" -eq 1 ]]; then
    CMD+=(--assistant "$ASSISTANT" --draft-block "$DRAFT_BLOCK")
fi
if [[ -n "$ADAPTER" ]]; then
    CMD+=(--adapters-dir "$ADAPTERS_DIR" --adapter "$ADAPTER" --adapter-strength "$ADAPTER_STRENGTH")
fi
for origin in "${CORS_ORIGINS[@]}"; do
    CMD+=(--cors-origin "$origin")
done
if [[ ${#AUTH_ARGS[@]} -gt 0 ]]; then
    CMD+=("${AUTH_ARGS[@]}")
fi

# --- Print configuration summary ---
cat <<EOF
=== MI50 256K Multi-Subagent Inference Gateway ===
  GPU VRAM:      ${FREE_VRAM_MIB} MiB free / ${TOTAL_VRAM_MIB} MiB total
  Host RAM:      ${AVAIL_RAM_MIB} MiB available / ${TOTAL_RAM_MIB} MiB total
  Max Context:   ${CAPACITY} tokens (256K), chunk=${CHUNK}, kv-mode=q4, adaptive-split-k=on
  Logs:          $LOG_FILE ($LOG_LEVEL), trace=$TRACE or touch $TRACE_FLAG
  Sampling:      temp=$TEMP top_k=$TOP_K top_p=$TOP_P seed=$SEED
  Vision:        $( [[ "$USE_VISION" -eq 1 ]] && echo "enabled" || echo "disabled" )
  Sessions:      up to ${MAX_SESSIONS} cached sessions (serial generation)
  VRAM Budget:   base~${BASE_VRAM_MIB} MiB + L1 cache ${KV_CACHE_VRAM_MIB} MiB = ~${TOTAL_NEEDED_VRAM_MIB} MiB
  L2 RAM Cache:  ${KV_CACHE_RAM_MIB} MiB (2 GiB pinned zero-memcpy DMA + pageable overflow)
  Checkpoints:   every ${KV_CACHE_CHECKPOINT_TOKENS} tokens (+ end-of-turn & session-switch snapshot)
  DFlash-2:      $( [[ "$USE_ASSISTANT" -eq 1 ]] && echo "sampling=${SPEC_DRAFT_SAMPLING} (block=${DRAFT_BLOCK})" || echo "disabled" )
  LoRA Adapter:  $( [[ -n "$ADAPTER" ]] && echo "${ADAPTER} (strength=${ADAPTER_STRENGTH})" || echo "disabled" )
  Endpoint:      http://${HOST}:${PORT}/v1  |  Dashboard: http://${HOST}:${PORT}/dashboard
  Subagent Tip:  Pass distinct X-Session-Id (e.g. subagent-1, subagent-2, subagent-3) per agent.
                 Sampled DFlash-2 requires top_k=2..64 and an enabled sampling mode.
EOF

if (( FREE_VRAM_MIB < BASE_VRAM_MIB )); then
    echo "ERROR: insufficient free VRAM (${FREE_VRAM_MIB} MiB free < ~${BASE_VRAM_MIB} MiB required for 256K base engine)." >&2
    echo "       Stop other GPU processes using MI50 VRAM before starting, or pass --no-assistant to save ~1900 MiB." >&2
    if [[ "$DRY_RUN" -eq 0 ]]; then
        exit 1
    fi
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "--- Dry-run command ---"
    printf '%q ' "${CMD[@]}"
    echo
    exit 0
fi

exec "${CMD[@]}"
