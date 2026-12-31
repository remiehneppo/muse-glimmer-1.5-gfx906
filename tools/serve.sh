#!/usr/bin/env bash
# Optimized MI50 32 GiB inference launcher with 256K default context and 3 cached subagent
# sessions with automatic L1 HBM2 -> L2 Host RAM demotion/promotion.
set -euo pipefail

CALLER_PWD="$PWD"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

resolve_caller_path() {
    local p="$1"
    if [[ "$p" == "~" ]]; then
        printf '%s\n' "$HOME"
    elif [[ "$p" == "~/"* ]]; then
        printf '%s/%s\n' "$HOME" "${p#~/}"
    elif [[ "$p" == /* ]]; then
        printf '%s\n' "$p"
    else
        printf '%s/%s\n' "$CALLER_PWD" "$p"
    fi
}

# Hard invariant: never spoof gfx version on native MI50 (gfx906).
unset HSA_OVERRIDE_GFX_VERSION

# --- Tunable defaults sized for MI50 32 GiB HBM2 + 64 GiB Host DDR4 RAM ---
HOST="${MUSE_HOST:-127.0.0.1}"
PORT="${MUSE_PORT:-8000}"
BINARY="${MUSE_BINARY:-build-native-hip/muse-run}"
PYTHON_BIN="${MUSE_PYTHON:-.venv/bin/python}"
MODEL_ARG=""
HF_REPO="${MUSE_HF_REPO:-}"
ADAPTER="${MUSE_ADAPTER:-}"
ADAPTER_STRENGTH="${MUSE_ADAPTER_STRENGTH:-0.75}"

TEMP="${MUSE_TEMP:-1.0}"
TOP_K="${MUSE_TOP_K:-64}"
TOP_P="${MUSE_TOP_P:-0.95}"
SEED="${MUSE_SEED:-906}"
CAPACITY="${MUSE_CAPACITY:-262144}"                   # 256K tokens
CHUNK="${MUSE_CHUNK:-512}"                            # Optimal FA2 TileK=64 + 64x64 GEMM
MAX_TOKENS="${MUSE_MAX_TOKENS:-2048}"                 # Default per-turn generation cap
unset BATCH_SLOTS  # CLI override, resolved after context normalization
MAX_SESSIONS="${MUSE_MAX_SESSIONS:-3}"                # 3 cached subagent KV sessions
KV_CACHE_VRAM_MIB="${MUSE_KV_CACHE_VRAM_MIB:-auto}"   # Auto up to 10240 MiB L1 HBM2
KV_CACHE_VRAM_CAP_MIB=10240                           # Maximum snapshot cache budget
KV_CACHE_RAM_MIB="${MUSE_KV_CACHE_RAM_MIB:-24576}"    # 24 GiB L2 Host RAM (2 GiB pinned + pageable)
KV_CACHE_BLOCK_TOKENS=512                             # Aligned with --chunk for Radix sharing
KV_CACHE_CHECKPOINT_TOKENS="${MUSE_KV_CHECKPOINT_TOKENS:-32768}"
KV_CACHE_MIN_TOKENS=512
SPEC_DRAFT_SAMPLING="${MUSE_SPEC_DRAFT_SAMPLING:-probabilistic}"
DRAFT_BLOCK="${MUSE_DRAFT_BLOCK:-}"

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
FUSE_GATE_UP="${MUSE_FUSE_GATE_UP:-0}"
INV_SHIFT="${MUSE_INV_SHIFT:-}"
INV_COMPACT="${MUSE_INV_COMPACT:-0}"
SKIP_ECC_CHECK=0

usage() {
    cat <<'EOF'
Usage: tools/serve.sh [options]

MI50 32 GiB inference gateway • 256K default context • grouped W4A8 • Q4 KV
Adaptive split-K and warmup are enabled. Defaults below assume no overrides.
Pass values as separate arguments. CLI options override environment settings.

Model source
  -m, --model PATH            Local model directory or glimmer-target.mi50 file
  -hf, --hf-repo REPO         Hugging Face repo ID (user/repo or user/repo@rev)

Network and authentication
  --host HOST                 Bind address (default: 127.0.0.1; use tailscale for Tailscale IPv4)
  --port PORT                 Listen port (default: 8000)
  --api-keys-file PATH        JSON object mapping API keys to workspaces
  --allow-anonymous           Permit access without keys on a non-local address
  --cors-origin ORIGIN        Allow a CORS origin (repeatable, default: none)

  Without keys, only localhost and 127.0.0.1 allow anonymous access by default.
  For Tailscale, configure a key file or MUSE_API_KEYS (JSON or key=workspace
  pairs separated by commas). Configured keys take priority over anonymous mode.

Generation and inputs
  --context-size, --ctx-size, --capacity N  Total prompt + output tokens
                              (default: 256K, max: 1M, minimum: prefill chunk)
                              Use 131072 or 128K. K = 1024, M = 1048576.
  --max-tokens N              Default output limit per turn (2048 tokens)
  --temp FLOAT                Temperature (default: 1.0, 0 selects greedy decoding)
  --top-k N                   Candidate count (default: 64, 1 selects greedy)
  --top-p FLOAT               Nucleus probability (default: 0.95)
  --seed N                    Sampling seed (default: 906)
  --no-vision                 Disable image input and skip loading vision weights

DFlash-2 (W4A16 assistant enabled by default)
  --spec-draft-sampling MODE  Strategy for sampled text with top-k 2 through 64
                              probabilistic  Correct draft samples (default)
                              auto           Select by measured cost per token
                              greedy         Sample target and match greedy drafts
                              off            Use target for sampled requests
  --draft-block SIZE          4, 8, 16 or adaptive (default: 4 for probabilistic,
                              adaptive for all other modes)
  --no-assistant              Skip loading the assistant and disable all DFlash-2

  Greedy decoding can still use the assistant when sampled drafting is off.
  Image requests use the target. Probabilistic sampling can change seeded output.

LoRA
  --adapter NAME              mrfakename, AtomicChat or meepen (disabled by
                              default; auto-downloads and verifies SHA-256)
  --adapter-strength FLOAT    Adapter strength (default: 0.75)
  --no-lora                   Disable the adapter (overrides MUSE_ADAPTER)

Sessions and KV cache
  --batch-slots N             Concurrent slots (1..3, default 3 at 256K, otherwise 1). Extra slots use L1 budget
  --max-sessions N            Cached sessions (default: 3)
  --vram-mib N|auto           L1 cache in MiB (default: auto, up to 10240 MiB
                              in 256 MiB increments when sized automatically)
  --ram-mib N                 L2 cache in MiB (default: 24576, reserves 4096 MiB
                              of available host RAM)
  --checkpoint-tokens N       Intermediate checkpoint interval (default: 32768)
  --tail-checkpoint           Also checkpoint before the last prefill chunk
  --fuse-gate-up              Fuse gate/up projection with SwiGLU
  --inv-shift N               Invariant Octave Segment split count (2^N Global Q4
                              attention splits for pos >= 16384; 7, 8 or 9)
  --inv-compact               Compact empty leading Wave64 tiles per octave

  Use distinct X-Session-Id or prompt_cache_key values for prefix reuse.

Diagnostics
  --trace                     Time every GPU layer and bypass HIP Graph
  --trace-flag PATH           Trace while this file exists (.local/trace.enabled)
  --log-file PATH             JSONL log (default: .local/logs/inference.jsonl)
  --log-level LEVEL           debug, info (default), warning or error
  --skip-ecc-check            Skip the preflight MI50 RAS ECC check
  --dry-run                   Run preflight checks and print budgets and command
                              without starting the server
  -h, --help                  Print this help and exit before preflight checks

Environment-only settings
  MUSE_CHUNK sets the prefill chunk size (default: 512, range: 1 to 1024).
  MUSE_BINARY (build-native-hip/muse-run), MUSE_PYTHON (.venv/bin/python)
  MUSE_MODEL_DIR defaults to the path in .local/model-dir, then .local.
  MUSE_MODEL, MUSE_ASSISTANT, MUSE_VISION and MUSE_ADAPTERS_DIR override paths
  under that directory. MUSE_API_KEYS supplies inline keys as described above.

Environment defaults for CLI options
  MUSE_HF_REPO, MUSE_CAPACITY, MUSE_HOST, MUSE_PORT, MUSE_API_KEYS_FILE, MUSE_MAX_TOKENS, MUSE_TEMP,
  MUSE_TOP_K, MUSE_TOP_P, MUSE_SEED, MUSE_SPEC_DRAFT_SAMPLING, MUSE_DRAFT_BLOCK,
  MUSE_ADAPTER, MUSE_ADAPTER_STRENGTH, MUSE_BATCH_SLOTS, MUSE_MAX_SESSIONS, MUSE_KV_CACHE_VRAM_MIB,
  MUSE_KV_CACHE_RAM_MIB, MUSE_KV_CHECKPOINT_TOKENS, MUSE_TRACE (1 enables),
  MUSE_FUSE_GATE_UP, MUSE_INV_SHIFT, MUSE_INV_COMPACT,
  MUSE_TRACE_FLAG, MUSE_LOG_FILE, MUSE_LOG_LEVEL

Examples
  tools/serve.sh -hf tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50
  tools/serve.sh -m /path/to/muse-glimmer-1.5-gfx906 --dry-run
  tools/serve.sh --context-size 128K --dry-run
  tools/serve.sh --host tailscale --api-keys-file .local/keys.json
  tools/serve.sh --spec-draft-sampling auto
EOF
}

require_arg() { if [[ $# -lt 2 ]]; then echo "ERROR: missing value for $1" >&2; exit 2; fi; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        -m|--model) require_arg "$@"; MODEL_ARG="$(resolve_caller_path "$2")"; shift 2 ;;
        -hf|--hf-repo) require_arg "$@"; HF_REPO="$2"; shift 2 ;;
        --host) require_arg "$@"; HOST="$2"; shift 2 ;;
        --port) require_arg "$@"; PORT="$2"; shift 2 ;;
        --temp) require_arg "$@"; TEMP="$2"; shift 2 ;;
        --top-k) require_arg "$@"; TOP_K="$2"; shift 2 ;;
        --top-p) require_arg "$@"; TOP_P="$2"; shift 2 ;;
        --seed) require_arg "$@"; SEED="$2"; shift 2 ;;
        --no-vision) USE_VISION=0; shift ;;
        --context-size|--ctx-size|--capacity)
            if [[ $# -lt 2 ]]; then
                echo "ERROR: missing context size for $1" >&2
                exit 2
            fi
            CAPACITY="$2"; shift 2 ;;
        --max-tokens) require_arg "$@"; MAX_TOKENS="$2"; shift 2 ;;
        --batch-slots) require_arg "$@"; BATCH_SLOTS="$2"; shift 2 ;;
        --max-sessions) require_arg "$@"; MAX_SESSIONS="$2"; shift 2 ;;
        --vram-mib) require_arg "$@"; KV_CACHE_VRAM_MIB="$2"; shift 2 ;;
        --ram-mib) require_arg "$@"; KV_CACHE_RAM_MIB="$2"; shift 2 ;;
        --checkpoint-tokens) require_arg "$@"; KV_CACHE_CHECKPOINT_TOKENS="$2"; shift 2 ;;
        --tail-checkpoint) TAIL_CHECKPOINT=1; shift ;;
        --fuse-gate-up) FUSE_GATE_UP=1; shift ;;
        --inv-shift) require_arg "$@"; INV_SHIFT="$2"; shift 2 ;;
        --inv-compact) INV_COMPACT=1; shift ;;
        --no-assistant) USE_ASSISTANT=0; shift ;;
        --spec-draft-sampling) require_arg "$@"; SPEC_DRAFT_SAMPLING="$2"; shift 2 ;;
        --draft-block) require_arg "$@"; DRAFT_BLOCK="$2"; shift 2 ;;
        --adapter) require_arg "$@"; ADAPTER="$2"; shift 2 ;;
        --adapter-strength) require_arg "$@"; ADAPTER_STRENGTH="$2"; shift 2 ;;
        --no-lora) ADAPTER=""; shift ;;
        --api-keys-file) require_arg "$@"; API_KEYS_FILE="$(resolve_caller_path "$2")"; shift 2 ;;
        --allow-anonymous) ALLOW_ANONYMOUS=1; shift ;;
        --cors-origin) require_arg "$@"; CORS_ORIGINS+=("$2"); shift 2 ;;
        --skip-ecc-check) SKIP_ECC_CHECK=1; shift ;;
        --trace) TRACE=1; shift ;;
        --trace-flag) require_arg "$@"; TRACE_FLAG="$(resolve_caller_path "$2")"; shift 2 ;;
        --log-file) require_arg "$@"; LOG_FILE="$(resolve_caller_path "$2")"; shift 2 ;;
        --log-level) require_arg "$@"; LOG_LEVEL="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -n "$MODEL_ARG" && -n "$HF_REPO" ]]; then
    echo "ERROR: specify either -m/--model or -hf/--hf-repo, not both." >&2
    exit 2
fi
if [[ "$KV_CACHE_VRAM_MIB" != "auto" && ! "$KV_CACHE_VRAM_MIB" =~ ^[0-9]+$ ]]; then echo "ERROR: invalid KV_CACHE_VRAM_MIB '$KV_CACHE_VRAM_MIB' (use auto or a non-negative integer)." >&2; exit 2; fi
if [[ ! "$KV_CACHE_RAM_MIB" =~ ^[0-9]+$ ]]; then echo "ERROR: invalid KV_CACHE_RAM_MIB '$KV_CACHE_RAM_MIB' (use a non-negative integer)." >&2; exit 2; fi
if [[ -n "$INV_SHIFT" && ! "$INV_SHIFT" =~ ^(7|8|9)$ ]]; then echo "ERROR: invalid INV_SHIFT '$INV_SHIFT' (must be 7, 8, or 9)." >&2; exit 2; fi

# Match Plan::ring_slots and normalize CLI or MUSE_CAPACITY to decimal tokens.
if [[ ! "$CHUNK" =~ ^[1-9][0-9]{0,3}$ ]] || (( CHUNK > 1024 )); then
    echo "ERROR: MUSE_CHUNK must be an integer from 1 to 1024." >&2
    exit 2
fi
if [[ "$CAPACITY" =~ ^([1-9][0-9]{0,6})([kKmM]?)$ ]]; then
    CAPACITY="${BASH_REMATCH[1]}"
    case "${BASH_REMATCH[2]}" in
        [kK]) CAPACITY=$((CAPACITY * 1024)) ;;
        [mM]) CAPACITY=$((CAPACITY * 1048576)) ;;
    esac
else
    echo "ERROR: invalid context size '$CAPACITY'. Use a token count, 128K or 1M." >&2
    exit 2
fi
if (( CAPACITY < CHUNK || CAPACITY > 1048576 )); then
    echo "ERROR: context size must be between $CHUNK and 1048576 tokens." >&2
    exit 2
fi

if (( CAPACITY == 262144 )); then
    DEFAULT_SLOTS=3
else
    DEFAULT_SLOTS=1
fi
BATCH_SLOTS="${BATCH_SLOTS-${MUSE_BATCH_SLOTS:-$DEFAULT_SLOTS}}"
if [[ ! "$BATCH_SLOTS" =~ ^[123]$ ]]; then
    echo "ERROR: --batch-slots must be 1, 2, or 3." >&2
    exit 2
fi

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

require_file "$PYTHON_BIN"
if [[ -n "$HF_REPO" ]]; then
    HF_ARGS=(--hf-repo "$HF_REPO")
    if [[ "$USE_ASSISTANT" -eq 0 ]]; then
        HF_ARGS+=(--no-assistant)
    fi
    if [[ "$USE_VISION" -eq 0 ]]; then
        HF_ARGS+=(--no-vision)
    fi
    MODEL_DIR=$("$PYTHON_BIN" tools/model_dir.py "${HF_ARGS[@]}")
    MODEL="$MODEL_DIR/glimmer-target.mi50"
elif [[ -n "$MODEL_ARG" ]]; then
    if [[ -d "$MODEL_ARG" ]] || [[ ! -e "$MODEL_ARG" && "$MODEL_ARG" != *.mi50 ]]; then
        MODEL_DIR="$MODEL_ARG"
        MODEL="$MODEL_DIR/glimmer-target.mi50"
    else
        MODEL="$MODEL_ARG"
        MODEL_DIR="$(dirname "$MODEL_ARG")"
    fi
else
    MODEL_DIR=$("$PYTHON_BIN" tools/model_dir.py)
    MODEL="${MUSE_MODEL:-$MODEL_DIR/glimmer-target.mi50}"
fi
ASSISTANT="${MUSE_ASSISTANT:-$MODEL_DIR/glimmer-assistant.mi50}"
VISION="${MUSE_VISION:-$MODEL_DIR/glimmer-vision.mi50}"
ADAPTERS_DIR="${MUSE_ADAPTERS_DIR:-$MODEL_DIR/adapters}"
TOKENIZER="$MODEL_DIR/target/tokenizer.json"
if [[ ! -e "$TOKENIZER" && -e "$MODEL_DIR/tokenizer.json" ]]; then
    TOKENIZER="$MODEL_DIR/tokenizer.json"
fi
CHAT_TEMPLATE="$MODEL_DIR/target/chat_template.jinja"
if [[ ! -e "$CHAT_TEMPLATE" && -e "$MODEL_DIR/chat_template.jinja" ]]; then
    CHAT_TEMPLATE="$MODEL_DIR/chat_template.jinja"
fi

if [[ "$USE_VISION" -eq 1 && -z "${MUSE_VISION:-}" && ! -e "$VISION" ]]; then
    echo "WARN: vision weights not found at $VISION; disabling vision." >&2
    USE_VISION=0
fi
if [[ "$USE_ASSISTANT" -eq 1 && -z "${MUSE_ASSISTANT:-}" && ! -e "$ASSISTANT" ]]; then
    echo "WARN: assistant weights not found at $ASSISTANT; disabling DFlash-2." >&2
    USE_ASSISTANT=0
fi

# Resolve after model discovery and CLI overrides. Block 4 led the 256K run in docs/results/mi50-dflash-auto.md.
if [[ "$USE_ASSISTANT" -eq 0 ]]; then
    SPEC_DRAFT_SAMPLING=off
elif [[ -z "$DRAFT_BLOCK" ]]; then
    if [[ "$SPEC_DRAFT_SAMPLING" == probabilistic ]]; then
        DRAFT_BLOCK=4
    else
        DRAFT_BLOCK=adaptive
    fi
fi

require_file "$BINARY"
require_file "$MODEL"
if [[ "$USE_VISION" -eq 1 ]]; then
    require_file "$VISION"
fi
require_file "$TOKENIZER"
require_file "$CHAT_TEMPLATE"
if [[ "$USE_ASSISTANT" -eq 1 ]]; then
    require_file "$ASSISTANT"
fi
if [[ -n "$ADAPTER" ]]; then
    ADAPTERS_DIR=$("$PYTHON_BIN" tools/model_dir.py --adapter "$ADAPTER" --adapters-dir "$ADAPTERS_DIR")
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

# WorkspacePlan uses 13 global layers, K and V each 160 B/token aligned to 256 B.
GLOBAL_KV_MIB=$(( (13 * 2 * ((CAPACITY * 160 + 255) / 256 * 256) + 1048575) / 1048576 ))
# Keep the 256K scratch reserve for smaller contexts. Beyond 128 partitions,
# each extra split holds 32 heads of (max, sum, 128 outputs) in FP32 per row.
EXTRA_SPLITS=$(( (CAPACITY + 2047) / 2048 - 128 ))
if (( EXTRA_SPLITS < 0 )); then EXTRA_SPLITS=0; fi
SCRATCH_MIB=$(( (1148 * (CHUNK < 512 ? 512 : CHUNK) + 511) / 512 + (EXTRA_SPLITS * CHUNK * 32 * 130 * 4 + 1048575) / 1048576 ))
LOCAL_KV_MIB=$(( (39 * 2 * (2048 + CHUNK) * 512 + 1048575) / 1048576 ))
# Target weights, KV, scratch, headroom, transfer staging and ROCm margin.
BASE_VRAM_MIB=$((13699 + LOCAL_KV_MIB + GLOBAL_KV_MIB + SCRATCH_MIB + 256 + 256 + 512))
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

VRAM_OUT=$(SKIP_ECC_CHECK="$SKIP_ECC_CHECK" "$PYTHON_BIN" - <<'PY'
import os
import sys

try:
    from tools.mi50_telemetry import find_mi50_card

    dev = find_mi50_card()
    total = int((dev / "mem_info_vram_total").read_text().strip()) >> 20
    used = int((dev / "mem_info_vram_used").read_text().strip()) >> 20
    free = max(0, total - used)
    print(total, free)
except Exception as exc:
    if os.environ.get("SKIP_ECC_CHECK") == "1":
        print(f"WARN: MI50 sysfs VRAM query unavailable ({exc}); skipping VRAM preflight.", file=sys.stderr)
        print(0, 0)
    else:
        raise
PY
)
read -r TOTAL_VRAM_MIB FREE_VRAM_MIB <<< "$VRAM_OUT"
if [[ ! "${TOTAL_VRAM_MIB:-}" =~ ^[0-9]+$ || ! "${FREE_VRAM_MIB:-}" =~ ^[0-9]+$ ]]; then
    echo "ERROR: unexpected VRAM telemetry output: '$VRAM_OUT'" >&2
    exit 1
fi

read -r TOTAL_RAM_MIB AVAIL_RAM_MIB < <(awk '/MemTotal:/ {t=int($2/1024)} /MemAvailable:/ {a=int($2/1024)} END {print t, a}' /proc/meminfo)

if [[ "$KV_CACHE_VRAM_MIB" == "auto" ]]; then
    if (( TOTAL_VRAM_MIB > 0 && FREE_VRAM_MIB > BASE_VRAM_MIB )); then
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
    --tokenizer "$TOKENIZER"
    --chat-template "$CHAT_TEMPLATE"
    --mode grouped
    --kv-mode q4
    --capacity "$CAPACITY"
    --chunk "$CHUNK"
    --batch-slots "$BATCH_SLOTS"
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
if [[ "$FUSE_GATE_UP" == 1 ]]; then
    CMD+=(--fuse-gate-up)
fi
if [[ -n "$INV_SHIFT" ]]; then
    CMD+=(--inv-shift "$INV_SHIFT")
fi
if [[ "$INV_COMPACT" == 1 ]]; then
    CMD+=(--inv-compact)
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
=== MI50 Multi-Subagent Inference Gateway ===
  Model:         ${MODEL}$( [[ -n "$HF_REPO" ]] && echo " (hf: $HF_REPO)" || true )
  GPU VRAM:      $( (( TOTAL_VRAM_MIB > 0 )) && echo "${FREE_VRAM_MIB} MiB free / ${TOTAL_VRAM_MIB} MiB total" || echo "unavailable (sysfs skipped)" )
  Host RAM:      ${AVAIL_RAM_MIB} MiB available / ${TOTAL_RAM_MIB} MiB total
  Max Context:   ${CAPACITY} tokens, chunk=${CHUNK}, kv-mode=q4, adaptive-split-k=on
  Logs:          $LOG_FILE ($LOG_LEVEL), trace=$TRACE or touch $TRACE_FLAG
  Sampling:      temp=$TEMP top_k=$TOP_K top_p=$TOP_P seed=$SEED
  Vision:        $( [[ "$USE_VISION" -eq 1 ]] && echo "enabled" || echo "disabled" )
  Sessions:      up to ${MAX_SESSIONS} cached sessions (${BATCH_SLOTS} active slots)
  VRAM Budget:   base~${BASE_VRAM_MIB} MiB + extra slots and L1 cache ${KV_CACHE_VRAM_MIB} MiB = ~${TOTAL_NEEDED_VRAM_MIB} MiB
  L2 RAM Cache:  ${KV_CACHE_RAM_MIB} MiB (2 GiB pinned zero-memcpy DMA + pageable overflow)
  Checkpoints:   every ${KV_CACHE_CHECKPOINT_TOKENS} tokens (+ end-of-turn & session-switch snapshot)
  DFlash-2:      $( [[ "$USE_ASSISTANT" -eq 1 ]] && echo "sampling=${SPEC_DRAFT_SAMPLING} (block=${DRAFT_BLOCK})" || echo "disabled" )
  LoRA Adapter:  $( [[ -n "$ADAPTER" ]] && echo "${ADAPTER} (strength=${ADAPTER_STRENGTH})" || echo "disabled" )
  Endpoint:      http://${HOST}:${PORT}/v1  |  Dashboard: http://${HOST}:${PORT}/dashboard
  Subagent Tip:  Pass distinct X-Session-Id (e.g. subagent-1, subagent-2, subagent-3) per agent.
                 Sampled DFlash-2 requires top_k=2..64 and an enabled sampling mode.
EOF

if (( TOTAL_VRAM_MIB > 0 && FREE_VRAM_MIB < BASE_VRAM_MIB )); then
    echo "ERROR: insufficient free VRAM (${FREE_VRAM_MIB} MiB free < ~${BASE_VRAM_MIB} MiB required for ${CAPACITY}-token base engine)." >&2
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
