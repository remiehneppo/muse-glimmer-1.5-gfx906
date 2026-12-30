# GLOSSARY

Domain vocabulary and deepened architecture terms for `muse-glimmer-1.5-gfx906`. Architecture terms follow `codebase-design` (`module`, `interface`, `implementation`, `depth`, `deep`, `shallow`, `seam`, `adapter`, `leverage`, `locality`).

## Core Runtime Concepts

- **Target Model**: Meta `Muse-Glimmer-1.5-30B-INT4` running the `grouped` W4A8 (`v_dot4_i32_i8`) path on MI50 (`gfx906`, Wave64) with default `GlobalQ4` KV (`--kv-mode q4`) per `ADR-0001`.
- **DFlash-2 Drafter**: Opt-in W4A16/BF16 speculative assistant (`--assistant`), kept isolated from target A8 quantization, `PrefixKey`, `DecodeGraphKey`, and LoRA.
- **Global Q4 KV**: Group-32 4-bit quantized KV cache (`20 B / 32` values) used by the 13 global blocks (`i % 4 == 3`).
- **SWA Ring**: Sliding-window ring buffer (`window = 2048` tokens, FP16) used by the 39 local blocks.
- **PrefixKey**: Identity tuple binding cached KV state to model revision, KV mode, attention schedule, and optional LoRA adapter (`nullopt` when disabled or zero strength).
- **WorkspacePlan**: Host-side VRAM layout and capacity planner (`src/workspace.hpp`) computing offsets and totals for weights, KV, L1 cache pool, scratch, and optional side allocations.

## Deepened Modules & Seams

- **ProjectionPlan**: Host-testable dispatch planner for W4A8 projections covering both repacked (`Rows = 128`, `M = 1..64` prefix/tail/split-K rules) and unaligned/row-major fallback paths.
- **W4Layout**: Unified W4 group arithmetic module (`src/w4_layout.hpp`) owning `Params`, `weight_group<128>`, nibble unpack/dot primitives, shape lookup, and shared target/DFlash tile repacking.
- **SessionCoordinator**: Host-testable `--serve` module owning JSONL request/response codec, workspace/session affinity, rewind/cache arbitration, and checkpoint cadence behind narrow ports.
- **ServeEnginePort**: Narrow engine execution seam injected into `SessionCoordinator` (production `MuseEngine` adapter, fake host adapter in CTest).
- **KvTierPort**: Single explicit L1 HBM2 / L2 Host RAM transfer seam replacing the six `if constexpr` capability probes on `SessionCache`, backed by `KvTransfer` in production and one unified fake adapter in CTest.
- **SlabAllocator**: 256-byte-aligned coalescing slab allocator shared by the L1 VRAM pool and pinned L2 Host RAM pool.
- **CheckpointCadence**: Single checkpoint boundary rule shared by `--serve` snapshot saves and DFlash expired-prefix skipping.
- **AttentionPlan**: Host-testable attention planner (`src/attention.hpp`) consolidating split schedules, verify subdivision (`<= 16`), sparse budgets, kernel variant selection, and reducer selection for `MuseEngine`, `attention.hip.cpp`, and CTest.
- **SpeculativeScheduler**: Unified speculative arbitration module combining `AdaptiveDraftPolicy`, `DraftCosts`, `PromptLookup`, tail/capacity guards, and skip math.
- **SpeculativeDriverPort**: Narrow target/drafter step seam enabling host CTest coverage of speculative verify, rollback, and EOS flows.
- **HipGraphSlot**: Shared RAII HIP Graph capture/replay/invalidation helper used by `MuseEngine` and `DFlashDrafter`.
- **GenerationBackend**: Python gateway seam (`tools/serve_backend.py`) with two adapters: `MuseServeBackend` (subprocess adapter in production) and `InMemoryBackend` (fast test adapter).
- **ExtraVramBudget**: Optional side-allocation budget (DMA staging, DFlash weights/taps, sparse scratch) folded into `WorkspacePlan::check_vram`.

## Multi-request serving (P21)

- **Active slot** holds one in-flight sequence, including target KV, assistant KV, prefix, sampler and rollback state. A parked session is a cached checkpoint.
- **ServeMux** owns admission and JSONL routing for multiple concurrent HTTP requests. A fresh internal handle distinguishes successive uses of a slot.
- **ServeTurn** tracks one native continuation and yields access to the shared HIP stream at prefill boundaries, verification dispatch and slow ACKs.
- **Segment** describes contiguous rows of one sequence within a packed target forward. Positions and attention are local to the sequence.
