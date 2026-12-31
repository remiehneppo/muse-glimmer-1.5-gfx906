# AGENTS.md

Repository instructions for `muse-glimmer-1.5-gfx906`: native C++20/HIP (`gfx906` Wave64) inference engine and FastAPI OpenAI-compatible gateway for Meta `Muse-Glimmer-1.5-30B-INT4` on a single AMD Instinct MI50 32 GiB. Global engineering rules (`rule://*`) apply across all tasks.

## Hard Invariants

1. **Meta QAT Weights & Arithmetic (`ADR-0001`)**:
   - Preserve pinned Meta `fractional_q4` codes, FP16 scale/offset, and SHA-256 digests (`tools/target.json`, `tools/assistant.json`, `docs/results/p7-adapters.json`). Never re-quantize base weights.
   - Target runs `grouped` W4A8 (`v_dot4_i32_i8`) with default `GlobalQ4` KV (`--kv-mode q4`).
   - DFlash-2 assistant runs W4A16/BF16 only (`--assistant`). Never apply target A8 quantization to assistant activations or KV.
   - GPU LoRA (`--adapter`) stays opt-in across CLI, gateway, and `tools/serve.sh` (auto-downloaded and SHA-256 verified from `docs/results/p7-adapters.json` when requested). Include adapter identity in `PrefixKey` and `DecodeGraphKey` and keep DFlash-2 assistant weights unchanged.
2. **Numerical Determinism**:
   - Keep FP32 summation order exact on the default fixed schedule so `tools/verify_gpu_trace.py` matches the 52-layer CPU reference.
   - Any optimization that changes FP32 reduction order (`v_dot2_f32_f16` attention, cross-group wave sums, warp-tree norms) must remain gated behind `--adaptive-split-k` until KL, PPL, top-1, and needle-recall audits pass on holdout suites.
3. **`gfx906` Kernel Discipline (MI50, 60 CU, Wave64, 64 KiB LDS/CU)**:
   - Every compiled HIP kernel must report `Wave64` and `private_segment_fixed_size == 0` (zero register spill) under `./tools/check-isa.sh`.
   - Respect VGPR occupancy cliffs (`256` VGPRs/SIMD, allocated in multiples of 4): `<= 64 VGPR` (16 waves/CU), `65..84 VGPR` (12 waves/CU), `85..128 VGPR` (8 waves/CU).
   - Host MI50 socket power cap is `178.0 W` (VBIOS `113-D1640200-043`); sysfs clock/undervolt tools default to read-only inspection and require explicit operator flags plus RAS ECC zero-error checks.
4. **Tiered Workflow & Documentation Sync**:
   - Classify changes `T0`–`T3` per `rule://sdd-workflow`. Architectural decisions live in `docs/adr/ADR-0001`..`ADR-0005`.
   - Keep system documentation (`README.md`, `docs/ARCHITECTURE.md`, `docs/BUILD.md`, `docs/SESSION_CACHE.md`, `docs/VISION.md`, `docs/INFERENCE_LOGGING.md`) in sync when behavior, flags, or layouts change.

## Context Pointers

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): Current system design, module map, technical decisions, W4A8/W4A16/Q4-KV math, tiered KV cache, HTTP gateway, optimization parameters, and compute/audit tools.
- [docs/BUILD.md](docs/BUILD.md): Host/HIP build, `.mi50` artifact preparation (Hugging Face `-hf` or self-conversion), CLI/chat/gateway launch presets, JSONL protocol, verification gates, and troubleshooting.
- [docs/SESSION_CACHE.md](docs/SESSION_CACHE.md): Tiered L1/L2 Radix KV cache, Responses API, and session handling.
- [docs/VISION.md](docs/VISION.md): Native dynamic-grid 28x28 Vision encoder pipeline.
- [docs/INFERENCE_LOGGING.md](docs/INFERENCE_LOGGING.md): Rotating JSONL telemetry, layer tracing, and multi-session dashboard guide.
- [docs/BENCHMARK_VS_LLAMACPP.md](docs/BENCHMARK_VS_LLAMACPP.md): MI50 benchmark methodology and results vs `llama.cpp`.
- [GLOSSARY.md](GLOSSARY.md): Domain vocabulary and deepened module seams (`W4Layout`, `ProjectionPlan`, `AttentionPlan`, `SessionCoordinator`, `KvTierPort`, `SpeculativeScheduler`, `GenerationBackend`, `ServeMux`).
- [docs/adr/README.md](docs/adr/README.md): Architectural decision index (`ADR-0001`..`ADR-0005`).

## Verification Gates

Run from the repository root (`unset HSA_OVERRIDE_GFX_VERSION` before MI50 GPU runs):

```sh
# 1. Host + HIP CTest suite (20 suites: 19 C++ host + Python unittest)
cmake --build build-native-hip -j
ctest --test-dir build-native-hip --output-on-failure

# 2. Python unit tests (quant, container, server, CLI model resolution)
.venv/bin/python -m unittest discover -v

# 3. gfx906 Wave64 & zero-spill static ISA audit
./tools/check-isa.sh build-native-hip/isa
```
