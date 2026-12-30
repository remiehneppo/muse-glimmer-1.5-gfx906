# AGENTS.md

Repository instructions for `muse-glimmer-1.5-gfx906`: native C++20/HIP (`gfx906` Wave64) inference engine and FastAPI OpenAI-compatible gateway for Meta `Muse-Glimmer-1.5-30B-INT4` on a single AMD Instinct MI50 32 GiB. Global engineering rules (`rule://*`) apply across all tasks.

## Hard Invariants

1. **Meta QAT Weights & Arithmetic (`ADR-0001`)**:
   - Preserve pinned Meta `fractional_q4` codes, FP16 scale/offset, and SHA-256 digests (`tools/target.json`, `tools/assistant.json`, `docs/results/p7-adapters.json`). Never re-quantize base weights.
   - Target runs `grouped` W4A8 (`v_dot4_i32_i8`) with default `GlobalQ4` KV (`--kv-mode q4`).
   - DFlash-2 assistant runs W4A16/BF16 only (`--assistant`). Never apply target A8 quantization to assistant activations or KV.
   - GPU LoRA (`--adapter`) stays opt-in for the direct CLI and gateway. The 256K launcher selects `mrfakename` at 0.75 by default (`--no-lora` disables it). Include adapter identity in `PrefixKey` and `DecodeGraphKey` and keep DFlash-2 assistant weights unchanged.
2. **Numerical Determinism**:
   - Keep FP32 summation order exact on the default fixed schedule so `tools/verify_gpu_trace.py` matches the 52-layer CPU reference.
   - Any optimization that changes FP32 reduction order (`v_dot2_f32_f16` attention, cross-group wave sums, warp-tree norms) must remain gated behind `--adaptive-split-k` until KL, PPL, top-1, and needle-recall audits pass on holdout suites.
3. **`gfx906` Kernel Discipline (MI50, 60 CU, Wave64, 64 KiB LDS/CU)**:
   - Every compiled HIP kernel must report `Wave64` and `private_segment_fixed_size == 0` (zero register spill) under `./tools/check-isa.sh`.
   - Respect VGPR occupancy cliffs (`256` VGPRs/SIMD, allocated in multiples of 4): `<= 64 VGPR` (16 waves/CU), `65..84 VGPR` (12 waves/CU), `85..128 VGPR` (8 waves/CU).
   - Host MI50 socket power cap is `178.0 W` (VBIOS `113-D1640200-043`); sysfs clock/undervolt tools default to read-only inspection and require explicit operator flags plus RAS ECC zero-error checks.
4. **Tiered Workflow & Documentation Sync**:
   - Classify changes `T0`–`T3` per `rule://sdd-workflow`. Architectural shifts (`P11` tiered KV / batched decode, `P12` `.mi50` v2 container) follow `docs/adr/ADR-0002-*` and `docs/adr/ADR-0003-*`.
   - Update `docs/tickets/P*.md` checklists and run `python -m tools.progress --write` before committing doc/ticket updates.

## Context Pointers

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): Current system design, module map, technical decisions, W4A8/W4A16/Q4-KV math, tiered KV cache, HTTP gateway, optimization parameters, and compute/audit tools.
- [docs/BUILD.md](docs/BUILD.md): Host/HIP build, `.mi50` artifact preparation, CLI/chat/gateway launch presets, JSONL protocol, verification gates, and troubleshooting.
- [GLOSSARY.md](GLOSSARY.md): Domain vocabulary and deepened module seams (`W4Layout`, `ProjectionPlan`, `AttentionPlan`, `SessionCoordinator`, `KvTierPort`, `SpeculativeScheduler`, `GenerationBackend`).
- [docs/tickets/README.md](docs/tickets/README.md) & [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md): Phase checklists and `tools.progress` dashboard.
- [docs/adr/README.md](docs/adr/README.md): Architectural decision index (`ADR-0001`..`ADR-0004`, including `docs/adr/ADR-0004-dflash-sampling.md`).

## Verification Gates

Run from the repository root (`unset HSA_OVERRIDE_GFX_VERSION` before MI50 GPU runs):

```sh
# 1. Host + HIP CTest suite (19 suites: 18 C++ host + Python unittest)
cmake --build build-native-hip -j
ctest --test-dir build-native-hip --output-on-failure

# 2. Python unit tests (quant, container, server, progress dashboard)
.venv/bin/python -m unittest discover -v

# 3. Ticket DAG & progress dashboard check
.venv/bin/python -m tools.progress --check

# 4. gfx906 Wave64 & zero-spill static ISA audit
./tools/check-isa.sh build-native-hip/isa
```
