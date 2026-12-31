# MI-Kernel (`muse-glimmer-1.5-gfx906`)

**A native C++20/HIP (`gfx906` Wave64) inference engine, OpenAI-compatible gateway, and offline telemetry dashboard for Meta's `Muse-Glimmer-1.5-30B-INT4` on a single AMD Instinct MI50 32 GiB.**

Built from scratch for GCN5 / Vega 20 (`gfx906`) without re-quantizing Meta's QAT weights: native `fractional_q4` W4A8 (`v_dot4_i32_i8`), **1M-token context in 18.65 GiB VRAM**, **+30% to +58% faster than `llama.cpp` (`mi50-gfx906`)** in target-only speed, **2×–3.9× faster with DFlash-2 W4A16 speculative decoding**, native multimodal Vision, GPU LoRA, and a **726.75 GB/s** L1 HBM2 / L2 Host RAM Radix KV Session Cache for multi-turn coding agents.

> **Documentation:** [Architecture & Math (VI)](docs/ARCHITECTURE.md) · [Build & Operations (VI)](docs/BUILD.md) · [Benchmarks vs `llama.cpp` (VI)](docs/BENCHMARK_VS_LLAMACPP.md) · [Vision Pipeline (VI)](docs/VISION.md) · [Session Cache & Gateway (VI)](docs/SESSION_CACHE.md) · [Inference Logging & Tracing (VI)](docs/INFERENCE_LOGGING.md) · [Glossary](GLOSSARY.md) · [ADRs](docs/adr/README.md)

---

## Highlights

- **Exact Meta QAT Weight Preservation (`ADR-0001`):** Runs pinned `meta-models/Muse-Glimmer-1.5-30B-INT4` (`a40eef960bfbb0afd41ced4ba1fc168f46d968bf`) `fractional_q4` codes and FP16 scales/offsets directly via `v_dot4_i32_i8` (`--mode grouped`)—no GGUF re-quantization.
- **1,048,576-Token Context on One 32 GiB MI50:** Matches Meta's hybrid layout—39 local SWA-2048 layers in FP16 (`512 B/tok`) + 13 global layers in group-32 Q4 (`160 B/tok`, `--kv-mode q4`), fitting **1M tokens in `18.65 GiB` total VRAM** (vs `27.81 GiB` FP16).
- **Hand-Tuned `gfx906` Wave64 Kernels:** XOR-swizzle `64×64` W4A8 GEMM (`0.00` LDS bank conflicts, `85.63% VALUBusy`), FlashAttention-2 prefill (`TileQ=4`, `16 waves/CU`), Invariant Octave Segments (`Fa2Inv`) for bit-exact speculative verify up to 256K, HIP Graph capture across all 52 layers + full-vocab sampler, and static ISA auditing (`0` VGPR spill, `0` dynamic stack across all 13 HIP units).
- **DFlash-2 W4A16/BF16 Speculative Drafter (`--assistant`):** 5-layer W4A16 (`v_dot2_f32_f16` / `v_pk_fma_f16`) assistant sharing target embeddings/LM head (`~1.85 GiB` extra VRAM). Supports exact greedy verify (`95–159 tok/s`) and experimental sampled speculation (`--spec-draft-sampling {off,greedy,probabilistic,auto}`, `ADR-0004`).
- **Native Multimodal Vision (`--vision`):** Dynamic 28×28-grid image encoder (`glimmer-vision.mi50`, 50 layers, optional `--vision-a8` W4A8/W8A8 acceleration) accepting inline PNG/JPEG via OpenAI `image_url` / `input_image`.
- **Tiered Radix KV Session Cache (`ADR-0002`):** 256-byte `SlabAllocator` over an L1 HBM2 VRAM pool + L2 Pinned/Pageable Host RAM with coalesced multi-plane DMA (`726.75 GB/s` D2D, **0.50–0.57 ms** to restore 8K context from L1; **9.86 ms** at `11.75 GB/s` from L2).
- **GPU LoRA FP32 (`--adapter`):** Opt-in SHA-256-pinned GGUF/PEFT adapters (`AtomicChat`, `mrfakename`, `meepen`) auto-downloaded from upstream Hugging Face repos when requested, isolated in `PrefixKey` and `DecodeGraphKey`, zero overhead when disabled.
- **Multi-Slot Concurrent Serving (`ADR-0005`):** Shares one weight copy across up to **3 concurrent DFlash sessions** (`--batch-slots 1..3`, default `3` at 256K in `tools/serve.sh`) via `ServeMux` with per-slot KV, assistant ring, RNG, and rollback state.
- **Simple `llama.cpp`-Style Model Loading (`-hf` / `-m`):** Load pre-converted `.mi50` artifacts directly from Hugging Face (`-hf tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50`) or any local directory / `glimmer-target.mi50` file (`-m PATH`) across `tools/serve.sh`, `tools/server.py`, and `tools/chat.py`.
- **OpenAI-Compatible Gateway & Offline Dashboard (`tools/server.py`):** `/v1/chat/completions`, `/v1/responses` (with `previous_response_id`), `/v1/models`, SSE streaming, ATEM tool calling & private reasoning separation, workspace isolation, hardware RAS ECC fail-closed telemetry, per-layer GPU tracing, and a zero-CDN live dashboard at `/dashboard`.

---

## Benchmarks (AMD Instinct MI50 32 GiB, `gfx906`, ROCm 7.14, 178 W Cap)

### 1. Head-to-Head vs `llama.cpp` (`mi50-gfx906` branch, `de1146226`)

Measured sequentially on the same MI50 32 GiB (`-fa 1 -ctk q4_0 -ctv q4_0 -b 2048 -ub 512`, target-only, no LoRA, no DFlash-2). Sources: [mi50-vs-llama.json](docs/results/mi50-vs-llama.json), [p12-01-gemm-prefill-mi50.json](docs/results/p12-01-gemm-prefill-mi50.json).

| Benchmark | `llama.cpp` (`Q4_0`) | MI-Kernel (Fixed FP32) | MI-Kernel (`--adaptive-split-k`) | Speedup vs `llama.cpp` |
|---|---:|---:|---:|---:|
| **Prefill `pp128`** | `330.6 tok/s` | `482.6 tok/s` | `485.3 tok/s` | **+46.8%** (`1.47×`) |
| **Prefill `pp512`** | `378.5 tok/s` | `531.0 tok/s` | `529.1` → **`597.1 tok/s`** *(post-P12)* | **+40% → +57.8%** |
| **Prefill `pp8192`** | `350.5 tok/s` | `406.5 tok/s` | `405.3` → **`519.8 tok/s`** *(post-P12)* | **+16% → +48.3%** |
| **Prefill 32K (`pos=32256, chunk=512`)** | `1,735.4 ms` | — | **`1,270.7 ms`** *(post-P12)* | **1.366× faster** |
| **Decode `tg128` (`depth=0`)** | `34.1 tok/s` | `44.1 tok/s` | **`44.1 tok/s`** | **+29.4%** (`1.29×`) |
| **Decode `tg128` (`depth=8192`)** | `31.7 tok/s` | `32.5 tok/s` | **`41.3 tok/s`** | **+30.6%** (`1.31×`) |

> **Comparison caveat:** `llama.cpp` runs a synthetic architecture-matched `Q4_0` GGUF (block size 32) with `Q4_0` KV, whereas MI-Kernel runs Meta's real QAT `fractional_q4` (group size 256) with FP16 SWA + Q4 Global KV. This is a system throughput comparison, not a same-quantizer quality equivalence test.

### 2. Long-Context Scaling, Speculative Decoding & Memory (`--kv-mode q4 --adaptive-split-k`)

| Context Depth | Total VRAM (no L1 pool) | Target Prefill | Target Decode | DFlash-2 Decode (Sampled, LoRA `0.75`) | Notes & Sources |
|---:|---:|---:|---:|---:|---|
| **Short (`<= 2K`)** | `~14.5 GiB` | `597.1 tok/s` (`512`) | `44.1 tok/s` | `95–159 tok/s` *(greedy)* | [p12-01](docs/results/p12-01-gemm-prefill-mi50.json) |
| **8K** | `~14.5 GiB` | `519.8 tok/s` | `40.1–41.3 tok/s` | `38.6 tok/s` (`Prob4`) / `38.3` (`Auto`) | [mi50-dflash-auto.md](docs/results/mi50-dflash-auto.md) |
| **32K** | `~14.6 GiB` | `446.7 tok/s` | `38.3 tok/s` | `40.0 tok/s` (`Auto`) | [mi50-dflash-auto.md](docs/results/mi50-dflash-auto.md) |
| **64K** | `~14.8 GiB` | — | `36.8–37.4 tok/s` | — | [mi50-p15.md](docs/results/mi50-p15.md) |
| **128K** | `~15.0 GiB` | `278.4–294.5 tok/s` | `32.7–33.3 tok/s` | `58.6` (`Prob4`) / `62.1 tok/s` (`S&M4`) | Needle recall `9/9` (`100%`); [mi50-dflash-auto.md](docs/results/mi50-dflash-auto.md) |
| **256K** | `~15.6 GiB` | — | `27.3–27.4 tok/s` | `48.4` (`Prob4`) / `39.3 tok/s` (`Auto`) | `+43%` to `+77%` over target; [mi50-dflash-auto.md](docs/results/mi50-dflash-auto.md) |
| **1,048,576 (1M)** | **`18.65 GiB`** | — | `12.75 tok/s` | — | vs `27.81 GiB` FP16 KV (saves `9.15 GiB`) |

### 3. Startup & KV Session Cache Latency

| Operation | Measured Result | Baseline / Alternative | Source |
|---|---:|---:|---|
| NVMe warm load (no SHA) | **`2.72 s`** | Single-FD 4-thread `pread()` + `82 ms` GPU repack | [ADR-0003](docs/adr/ADR-0003-prerepacked-container-v2.md) |
| NVMe warm load (`--verify-sha`) | **`6.76 s`** (`12.6×` faster) | `84.96 s` single-thread C++ SHA-256 | [ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| NVMe cold load (`--direct-io`) | **`9.93 s`** (`1.65 GB/s`, 92% NVMe peak) | 4096-byte aligned `O_DIRECT` | [ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| L1 HBM2 8K session restore | **`0.50–0.57 ms`** (`726.75 GB/s` D2D) | Partition-camping rotated `kv_scatter_gather_planes` | [ADR-0002](docs/adr/ADR-0002-tiered-kv-and-batched-decode.md) |
| L2 Pinned RAM 8K session restore | **`9.86 ms`** (`11.75 GB/s`, `3.06×` faster) | `30.1 ms` legacy per-block transfer | [ADR-0002](docs/adr/ADR-0002-tiered-kv-and-batched-decode.md) |

---

## Key Technical Decisions, Rationale & Rejected Experiments

Every architectural choice in MI-Kernel was validated against MI50 hardware counters (`rocprofv3`) and quality gates (KL divergence, ΔPPL, top-1, and needle-in-a-haystack on real non-repeating text).

| Decision | Why We Chose It | Alternatives Tested & Rejected (With Numbers) |
|---|---|---|
| **Grouped W4A8 (`v_dot4_i32_i8`) + Global Q4 KV (`ADR-0001`)** | Preserves Meta's exact QAT parameters without re-quantization; halves Global KV from `512 B/tok` to `160 B/tok` so 1M context fits in `18.65 GiB`. | Removed `meta`, `bf16_lut`, `grouped_row`, `row_split_meta` paths after parity + speed audits showed `grouped` dominated both accuracy and throughput. |
| **Fixed FP32 default (`-ffp-contract=off`), opt-in `--adaptive-split-k`** | Guarantees reproducible FP32 summation order matching the 52-layer CPU trace (`tools/verify_gpu_trace.py`), while unlocking FA2, Wave64 split-K, and `Fa2Inv` when explicitly enabled. | Enabling reordered reductions unconditionally broke bitwise trace parity and hid subtle numerical drift. |
| **XOR-Swizzle `64×64` GEMM at `84 VGPR` (`12 waves/CU`)** | Eliminated LDS bank conflicts (`8.18 → 0.00`), lifted `v_dot4` ISA share (`49.1% → 65.4%`) and `VALUBusy` (`77.3% → 85.6%`), pushing `pp512` to `597.1 tok/s`. | **`<= 64 VGPR` / `16 waves/CU` (`62 VGPR`) was slower** (`841.15 ms` vs `802.25 ms` at 32K); `64×32_2×2` (`16.8 TOPS`) and `64×128` were rejected ([p12-01](docs/results/p12-01-gemm-prefill-mi50.json)). |
| **Invariant Octave Segments (`Fa2Inv`) for `pos >= 16K`** | Aligns segment boundaries between `M=1` decode and `M<=16` speculative verify (`105/105` bit-exact, `8/8 greedy_exact` at 128K/256K), lifting hybrid 256K decode `30.2 → 39.5 tok/s`. | Standard FA2 verify caused greedy token mismatch at step 3 at 256K; register K/V prefetch raised VGPR `62 → 93` and slowed decode `533 → 616 µs` at 128K; `TileQ=8` regressed ([mi50-p15.md](docs/results/mi50-p15.md)). |
| **Keep `--qk-int8` and `--sparse-prefill` opt-in (off by default)** | Real non-repeating text revealed quality degradation that synthetic repeating benchmarks masked (`2e-4` synthetic KL vs `0.0124` real KL). | `--qk-int8` gave only `+3.2%` at 128K for `98.4%` top-1; `--sparse-prefill` gave `+64–70%` at 128K but `KL = 0.026–0.096` (`K=16` rejected) ([mi50-p15.md](docs/results/mi50-p15.md)). |
| **Keep `.mi50` v1 + parallel `pread()` + `O_DIRECT` + `EVP_sha256` (`ADR-0003`)** | Profiling showed GPU weight repacking took only **`82 ms`**—the `84.96 s` bottleneck was 629 sequential `open()` calls + single-thread SHA-256. Fixed directly to `6.76 s` (`12.6×`). | Deferred `.mi50` v2 pre-repacked container format to avoid breaking artifact compatibility for an `82 ms` gain. |
| **L1 HBM2 + L2 Pinned RAM Radix Cache (`native`, no LZ4 default) (`ADR-0002`, `ADR-0005`)** | Coding agents switch between 2–3 long sessions; `~10 GiB` spare HBM2 gives sub-millisecond restores (`0.50 ms`), while up to 3 concurrent `ServeMux` slots share one weight copy. | `lz4` rarely achieved `>= 5%` savings on already-quantized Q4 KV while adding save latency. |
| **DFlash-2 isolated in W4A16/BF16, default `off` for sampling CLI (`ADR-0004`)** | Keeps drafter immune to A8 quantization error and LoRA weight changes; target retains sole acceptance authority. Sampling modes (`probabilistic`/`auto`) remain opt-in while `serve.sh` uses `probabilistic` block 4 based on 256K runs. | Full-session `DraftCosts` policy (`--draft-policy cost`) regressed short-prompt latency by `+4.54%` vs `adaptive` ([mi50-p18.md](docs/results/mi50-p18.md)). |

---

## System Architecture

```mermaid
flowchart LR
    Client["OpenAI SDK / Coding Agent (pi, Codex, Cline)"]

    subgraph Gateway["Python Gateway (tools/)"]
        Server["server.py (FastAPI, Auth, Limits)"]
        Atem["atem.py (ATEM Jinja, Tool Parser)"]
        VisPy["vision.py (PNG/JPEG 28x28 Grid)"]
        Dash["dashboard.py (Offline Telemetry SSE)"]
        Backend["serve_backend.py (MuseServeBackend)"]
    end

    subgraph Core["C++20 / HIP Engine (src/)"]
        Coord["session_coordinator.hpp (JSONL IPC)"]
        Engine["engine.hpp (MuseEngine, 52 Layers)"]
        Cache["session_cache.hpp (Radix LRU L1/L2)"]
    end

    subgraph Kernels["gfx906 Wave64 Compute & Memory"]
        GEMM["W4A8 GEMM / GEMV (v_dot4_i32_i8)"]
        Attn["FA2 / Wave64 / Fa2Inv (Q4 KV + SWA FP16)"]
        Spec["DFlash-2 W4A16/BF16 (v_dot2_f32_f16)"]
        Ext["Optional GPU LoRA & 50-Layer Vision"]
        HipGraph["HIP Graph (52L Decode + Sampler)"]
        L1["L1 HBM2 VRAM Pool (726 GB/s D2D)"]
        L2["L2 Host DDR4 RAM (11.75 GB/s PCIe)"]
    end

    Client -->|HTTP / SSE| Server
    Server --> Atem
    Server --> VisPy
    Server --> Dash
    Server --> Backend
    Backend -->|JSONL + SIGUSR1| Coord
    Coord --> Engine
    Coord --> Cache
    Engine --> GEMM
    Engine --> Attn
    Engine --> Spec
    Engine --> Ext
    Engine --> HipGraph
    Cache --> L1
    Cache --> L2
```

---

## Quickstart

### Requirements
- **Hardware:** Linux x86-64 with 1× **AMD Instinct MI50 32 GiB** (`gfx906`, PCI `0x1002:0x66a0`, 60 CU, Wave64). Always `unset HSA_OVERRIDE_GFX_VERSION` before GPU commands.
- **Toolchain:** CMake `>= 3.22`, C++20, ROCm (verified on `7.14.0-3`, AMD Clang/HIP + `llvm-readelf`/`llvm-objdump`), Python `3.10–3.12` (`uv` recommended). Optional: `libcrypto` (OpenSSL `EVP_sha256`), `liblz4`, OpenMP.

### 1. Install Python Dependencies & Build Native `gfx906` HIP Binaries

```bash
uv venv --python 3.12 .venv && . .venv/bin/activate
uv pip install -r requirements.txt -r tools/requirements-server.txt

R="${ROCM_PATH:-/opt/rocm}"
cmake -S . -B build-native-hip -DCMAKE_BUILD_TYPE=Release -DMUSE_HIP=ON \
  -DCMAKE_CXX_COMPILER="$R/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER="$R/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$R" -DCMAKE_PREFIX_PATH="$R" \
  -DCMAKE_HIP_FLAGS="--rocm-path=$R"
cmake --build build-native-hip -j"$(nproc)"
```

### 2. Prepare `.mi50` Artifacts (Pre-Converted Hugging Face or Self-Convert)

**Option A — Launch or download pre-converted `.mi50` v1 directly from Hugging Face:**

```bash
# Automatic download + cache + serve on 127.0.0.1:8000 in one command
tools/serve.sh -hf tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50

# Or download manually and verify SHA-256
hf download tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50 --local-dir /path/to/muse-glimmer-1.5-gfx906
cd /path/to/muse-glimmer-1.5-gfx906 && sha256sum -c SHA256SUMS.txt
```

**Option B — Self-convert from pinned Meta safetensors:**

```bash
# Target model (3 text shards, ~13.38 GiB)
.venv/bin/python -m tools.fetch_target .local/target
.venv/bin/python -m tools.convert .local/target .local/glimmer-target.mi50
.venv/bin/python -m tools.audit_artifact .local/target .local/glimmer-target.mi50

# Optional: DFlash-2 assistant (~1.8 GiB) and Vision encoder (shard 4)
.venv/bin/python -m tools.fetch_assistant .local/assistant
.venv/bin/python -m tools.convert_assistant .local/assistant .local/glimmer-assistant.mi50 \
  --target-config .local/target/config.json
.venv/bin/python -m tools.convert_vision --fetch
```

### 3. Launch the 256K OpenAI Gateway & Offline Dashboard

```bash
unset HSA_OVERRIDE_GFX_VERSION

# Pre-converted Hugging Face repo (binds 127.0.0.1:8000 by default; pass --host tailscale for Tailscale)
tools/serve.sh -hf tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50

# Local directory or glimmer-target.mi50 file
tools/serve.sh -m /path/to/muse-glimmer-1.5-gfx906

# Default directory from MUSE_MODEL_DIR / .local/model-dir / .local
tools/serve.sh

# Or launch tools.server directly (supports --assistant auto / --vision auto with -hf or -m)
.venv/bin/python -m tools.server -hf tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50 \
  --assistant auto --vision auto --allow-anonymous --port 8000 \
  --capacity 32768 --chunk 512 --adaptive-split-k --kv-cache-vram-mib 4096 --warmup
```

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `MUSE_MODEL_DIR` | `.local/model-dir`, then `.local` | Default local artifact directory |
| `MUSE_HF_REPO` | unset | Default Hugging Face repo ID for `-hf` / `--hf-repo` |
| `MUSE_HOST` / `MUSE_PORT` | `127.0.0.1` / `8000` | Gateway bind address and port (`--host tailscale` for Tailscale IPv4) |
| `MUSE_API_KEYS` | unset | Comma-separated `key=workspace` pairs (required for non-localhost unless `--allow-anonymous`) |
| `MUSE_CAPACITY` | `262144` (256K) | Total prompt + output token budget (`chunk..1M`) |
| `HSA_OVERRIDE_GFX_VERSION` | **must be unset** | Spoofing gfx version is rejected by `require_mi50()` |

Connect any OpenAI-compatible client (`base_url="http://127.0.0.1:8000/v1"`, `model="muse-glimmer-1.5-30b"`, `X-Session-Id` for KV prefix reuse) and open `http://127.0.0.1:8000/dashboard` for live telemetry.

Use distinct session IDs for concurrent agents. The Overview and Inference views show each slot’s phase, token counts, TTFT, decode rate and cancel control. Total decode sums the live per-request rates. The last batch size can differ from the number of busy slots. See the [multi-session dashboard guide](docs/INFERENCE_LOGGING.md#dashboard-đa-phiên) for queue visibility, cache budgets and the optional Chromium test.

---

## Verification Gates

```bash
# 1. Host + HIP CTest suite (20 suites: 19 C++ host + Python unittest)
cmake --build build-native-hip -j"$(nproc)"
ctest --test-dir build-native-hip --output-on-failure

# 2. Standalone Python unit tests
.venv/bin/python -m unittest discover -v

# 3. gfx906 Wave64 & zero-VGPR-spill static ISA audit (13 HIP units)
./tools/check-isa.sh build-native-hip/isa
```

---

## Scope & Known Limitations

- **Single-GPU, single-architecture focus:** Hand-tuned specifically for `Muse-Glimmer-1.5-30B-INT4` on AMD Instinct MI50 (`gfx906`, 60 CU, Wave64). Not a general-purpose multi-architecture runtime.
- **Experimental multi-slot serving (`ADR-0005`):** Up to 3 concurrent DFlash sessions share one weight copy in `tools/serve.sh` at 256K (`--batch-slots 3`); pass `--batch-slots 1` for serial serving.
- **Experimental opt-in modes:** Sampled DFlash-2 (`ADR-0004`), `--vision-a8`, `--qk-int8`, and `--sparse-prefill` remain opt-in while broader holdout evaluations continue.

---

## Repository Layout

```text
.
├── CMakeLists.txt           # Host, HIP gfx906 (MUSE_HIP), and OpenMP CPU reference builds
├── GLOSSARY.md              # Domain terminology and deepened module seams
├── src/                     # C++20/HIP engine (W4Layout, GEMM/GEMV, FA2/Wave64/Q4 KV,
│                            #   DFlash-2 W4A16, Vision, GPU LoRA, SessionCache, KvTransfer,
│                            #   SessionCoordinator, HIP Graph, sampling & microbenchmarks)
├── tools/                   # FastAPI gateway (server.py, serve_backend.py, serve_mux.py, atem.py),
│                            #   offline dashboard, launcher (serve.sh), HF/local model_dir.py,
│                            #   converters, CPU reference, ISA/ECC gates, layer tracing & benchmarks
├── tests/                   # 19 C++ host suites + Python unittest suites (20 CTest targets)
├── docs/
│   ├── ARCHITECTURE.md      # Detailed architecture, math, parameters & module map (VI)
│   ├── BUILD.md             # Build, artifact prep, presets, JSONL protocol & troubleshooting (VI)
│   ├── BENCHMARK_VS_LLAMACPP.md # Current + historical MI50 benchmarks vs llama.cpp (VI)
│   ├── VISION.md            # Native dynamic-grid Vision encoder & A8 experiments (VI)
│   ├── SESSION_CACHE.md     # Tiered KV cache, Responses API & dashboard guide (VI)
│   ├── INFERENCE_LOGGING.md # JSONL request telemetry & per-layer GPU tracing (VI)
│   ├── adr/                 # Architecture Decision Records (ADR-0001..ADR-0005)
│   ├── diagrams/            # MI50 execution & memory hierarchy diagram (.drawio)
│   └── results/             # Referenced benchmark reports, raw evidence & pinned manifests
└── .local/                  # Local model-dir pointer & runtime logs (gitignored)
```
