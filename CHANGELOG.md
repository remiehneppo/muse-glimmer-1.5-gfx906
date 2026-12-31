# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-31

### Highlights

- First full release of **MI-Kernel (`muse-glimmer-1.5-gfx906`)**: a native C++20/HIP (`gfx906` Wave64) inference engine, OpenAI-compatible FastAPI gateway, and offline telemetry dashboard for Meta's `Muse-Glimmer-1.5-30B-INT4` on a single AMD Instinct MI50 32 GiB.

### Added

#### Engine & `gfx906` Kernels
- Exact Meta QAT `fractional_q4` W4A8 inference via `v_dot4_i32_i8` (`--mode grouped`, `ADR-0001`) with no base weight re-quantization.
- Hybrid 1,048,576-token context in `18.65 GiB` total VRAM using 39 FP16 SWA-2048 layers (`512 B/tok`) and 13 group-32 Global Q4 KV layers (`160 B/tok`, `--kv-mode q4`).
- Hand-tuned XOR-swizzle `64x64` W4A8 prefill GEMM (`0.00` LDS bank conflicts, `85.63% VALUBusy`).
- FlashAttention-2 prefill (`TileQ=4`, `16 waves/CU`) and Invariant Octave Segments (`Fa2Inv`) for bit-exact speculative verify up to 256K.
- Full 52-layer decode and full-vocab sampler HIP Graph capture.
- Fixed FP32 summation order by default (`-ffp-contract=off`), with opt-in `--adaptive-split-k` unlocking reordered reductions and FA2/`Fa2Inv` speedups.
- Static `gfx906` Wave64 and zero-VGPR-spill ISA gate (`./tools/check-isa.sh`, `private_segment_fixed_size == 0` across all 13 HIP units).

#### Speculative Decoding, Vision & LoRA
- 5-layer DFlash-2 W4A16/BF16 speculative drafter (`--assistant`, `v_dot2_f32_f16` / `v_pk_fma_f16`, ~`1.85 GiB` extra VRAM) supporting exact greedy verify (`95–159 tok/s`) and opt-in sampled speculation (`--spec-draft-sampling {off,greedy,probabilistic,auto}`, `ADR-0004`).
- Native dynamic 28x28-grid 50-layer Vision encoder (`--vision`, `glimmer-vision.mi50`, optional `--vision-a8`) accepting inline PNG/JPEG via OpenAI `image_url` / `input_image`.
- Opt-in SHA-256-pinned GPU LoRA FP32 (`--adapter`) auto-downloaded on demand from upstream Hugging Face repositories (`AtomicChat`, `mrfakename`, `meepen`) and isolated in `PrefixKey` and `DecodeGraphKey`.

#### Serving, Tiered KV Cache & Gateway
- Tiered Radix LRU KV Session Cache (`ADR-0002`) with 256-byte `SlabAllocator`: L1 HBM2 VRAM pool (`726.75 GB/s` D2D, `0.50–0.57 ms` 8K restore) and L2 Host RAM (`11.75 GB/s`, `9.86 ms` 8K restore).
- Multi-slot concurrent serving (`ADR-0005`) sharing one weight copy across up to 3 concurrent DFlash sessions via `ServeMux` (`--batch-slots 1..3`, default `3` at 256K in `tools/serve.sh`).
- Portable `llama.cpp`-style model loading (`-hf` / `-m`) across `tools/serve.sh`, `tools/server.py`, and `tools/chat.py`, including `--assistant auto` and `--vision auto` in `tools/server.py`.
- FastAPI OpenAI-compatible gateway (`tools/server.py`) with `/v1/chat/completions`, `/v1/responses` (`previous_response_id`), `/v1/models`, SSE streaming, ATEM tool calling and reasoning separation, workspace isolation, hardware RAS ECC fail-closed telemetry, rotating JSONL request logs, per-layer GPU tracing, and an offline zero-CDN live dashboard at `/dashboard`.

### Measured MI50 Highlights (ROCm 7.14, 178 W Cap)

- Target-only `pp512`: `597.1 tok/s` (`+57.8%` vs `llama.cpp` `Q4_0` at `378.5 tok/s`).
- Target-only `pp8192`: `519.8 tok/s` (`+48.3%` vs `llama.cpp` `Q4_0` at `350.5 tok/s`).
- Target-only `tg128` (`depth=0`): `44.1 tok/s` (`+29.4%` vs `llama.cpp` `Q4_0` at `34.1 tok/s`).
- Target-only `tg128` (`depth=8192`): `41.3 tok/s` (`+30.6%` vs `llama.cpp` `Q4_0` at `31.7 tok/s`).
- 128K needle recall: `9/9` (`100%`).
- 1,048,576-token context: `12.75 tok/s` decode in `18.65 GiB` total VRAM (saves `9.15 GiB` vs FP16 KV).
- NVMe warm load: `2.72 s` (`6.76 s` with `--verify-sha`, `12.6x` faster than legacy single-thread SHA-256).

### Pinned Model Revisions & Artifacts

- **Pre-converted `.mi50` v1 artifacts:** `tools/serve.sh -hf tieubaoca/Muse-Glimmer-1.5-30B-INT4-mi50`
- **Target safetensors:** `meta-models/Muse-Glimmer-1.5-30B-INT4` @ `a40eef960bfbb0afd41ced4ba1fc168f46d968bf`
- **Assistant safetensors:** `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` @ `1966a87abdb368b106ae19d1382667ecf6d0b928`

### Known Limitations

- Single-GPU, single-architecture focus: tuned specifically for `Muse-Glimmer-1.5-30B-INT4` on AMD Instinct MI50 (`gfx906`, 60 CU, Wave64).
- Multi-slot serving (`ADR-0005`), sampled DFlash-2 (`ADR-0004`), `--vision-a8`, `--qk-int8`, and `--sparse-prefill` remain experimental/opt-in where documented.

[1.0.0]: https://github.com/remiehneppo/muse-glimmer-1.5-gfx906/releases/tag/v1.0.0
