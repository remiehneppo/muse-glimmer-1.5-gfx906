# Kiến trúc hệ thống MI-Kernel (`muse-glimmer-1.5-gfx906`)

Tài liệu này mô tả thiết kế kỹ thuật hiện tại của hệ thống suy luận cục bộ **Meta `Muse-Glimmer-1.5-30B-INT4`** trên một GPU **AMD Instinct MI50 32 GiB (`gfx906`)**, bao gồm kiến trúc phần mềm, các quyết định kỹ thuật đã chốt, công thức toán học và kernel tính toán, cơ chế quản lý bộ nhớ/KV cache, danh mục tham số tối ưu hệ thống và bộ công cụ tính toán/kiểm định.

Xem thêm:
- [Hướng dẫn build, cấu hình và khởi chạy hệ thống](BUILD.md)
- [Cache KV phân tầng & HTTP Gateway](SESSION_CACHE.md)
- [Pipeline Vision 28×28](VISION.md)
- [Log inference, trace GPU & dashboard đa phiên](INFERENCE_LOGGING.md)
- [Benchmark so sánh với `llama.cpp`](BENCHMARK_VS_LLAMACPP.md)
- [Bảng thuật ngữ miền & ranh giới module](../GLOSSARY.md)
- [Chỉ mục Quyết định Kiến trúc (ADR)](adr/README.md)
- [Sơ đồ phân cấp thực thi & bộ nhớ MI50 (draw.io)](diagrams/H01-mi50-execution-and-memory-hierarchy.drawio)

---

## 1. Tổng quan hệ thống và nền tảng phần cứng

**MI-Kernel** là engine suy luận C++20/HIP viết trực tiếp cho kiến trúc **GCN5 / Vega 20 (`gfx906`)** kết hợp cổng HTTP OpenAI-compatible bằng Python/FastAPI (`tools/server.py`). Hệ thống giữ nguyên hoàn toàn trọng số QAT INT4 gốc của Meta mà không lượng tử hóa lại, hỗ trợ ngữ cảnh lên đến **1.048.576 token (1M)** trên một card 32 GiB, kèm hai mở rộng tùy chọn: bộ nháp suy đoán **DFlash-2 W4A16/BF16** (`--assistant`) và **GPU LoRA FP32** (`--adapter`).

### 1.1. Đặc tính phần cứng mục tiêu (AMD Instinct MI50 32 GiB)

| Thông số phần cứng | Giá trị thực tế | Hệ quả thiết kế trực tiếp |
|---|---|---|
| Kiến trúc & PCI ID | `gfx906` (`0x1002:0x66a0`), 60 CU, Wave64 | `device.hpp::require_mi50()` xác minh đúng 60 CU, Wave64, 30–32 GiB VRAM và cấm đặt `HSA_OVERRIDE_GFX_VERSION`. |
| Dung lượng & băng thông HBM2 | `32.732 MiB` khả dụng, thực đo `~770,5 GB/s` | Đủ chứa trọng số target `~13,38 GiB` + KV Global Q4 tới 1M token (`~18,65 GiB` tổng) hoặc dành `4–12 GiB` cho L1 KV Session Cache. |
| LDS & thanh ghi VGPR | `64 KiB` LDS/CU; `256` VGPR/SIMD (cấp theo bội 4) | Nấc occupancy cứng: `<= 64 VGPR` (`16 waves/CU`), `65..84 VGPR` (`12 waves/CU`), `85..128 VGPR` (`8 waves/CU`). Mọi kernel bắt buộc `0` VGPR spill và `private_segment_fixed_size == 0`; `muse_run` bắt buộc `0` SGPR spill, và allowlist SGPR spill duy nhất trong `check-isa.sh` chỉ áp dụng cho benchmark `small_m_gemm<16>` trong đơn vị `gemm` (`<= 65`). |
| Tập lệnh tăng tốc | `v_dot4_i32_i8` (`sdot4`), `v_dot2_f32_f16` (`fdot2`), `v_pk_fma_f16`, DPP | Target W4A8 dùng `v_dot4_i32_i8`; DFlash-2 W4A16 dùng `v_dot2_f32_f16` và `v_pk_fma_f16`; giảm tổng nội bộ wave ưu tiên DPP/`ds_swizzle` thay vì LDS. |
| Kết nối host & nguồn | PCIe Gen3 x16 (`~12,4 GB/s`), VBIOS cap `178,0 W` | Coalesced DMA với pinned pool L2 đạt `~11,7–11,9 GB/s`; công cụ telemetry giám sát công suất và bắt buộc RAS ECC = 0 lỗi. |

### 1.2. Kiến trúc tổng thể luồng dữ liệu

```mermaid
flowchart TB
    Client["Client / OpenAI SDK / Coding Agent"] -->|"HTTP / SSE (Bearer Auth)"| Server["tools/server.py (FastAPI + Auth + Limits)"]
    Server -->|"ATEM Jinja + Tokenizer SHA-256"| Atem["tools/atem.py"]
    Server -->|"Metrics + Telemetry SSE"| Dash["tools/dashboard.py + dashboard.html"]
    Server -->|"GenerationBackend protocol"| Backend["tools/serve_backend.py (MuseServeBackend)"]
    Backend -->|"JSONL + cancel theo handle (S>1) hoặc SIGUSR1 (S=1)"| Coord["src/session_coordinator.hpp (SessionCoordinator)"]

    Coord -->|"ServeEnginePort"| Engine["src/engine.hpp (MuseEngine - 52 layers)"]
    Coord -->|"KvTierPort"| Cache["src/session_cache.hpp (Radix LRU L1/L2)"]

    Engine -->|"ProjectionPlan / W4Layout"| GEMM["src/dispatch_gemm.hpp + gemm.hpp + gemv.hpp"]
    Engine -->|"AttentionPlan"| Attn["src/attention.hpp + prefill_attention.hpp + wave_attention.hpp + sparse_attention.hpp"]
    Engine -->|"Global Q4 / SWA FP16"| KV["src/kv_q4_kernels.hpp + attention_kernels.hpp"]
    Engine -->|"SpeculativeDriverPort"| Spec["src/speculative_scheduler.hpp + dflash.hpp (W4A16)"]
    Engine -->|"Optional FP32 Split-K"| LoRA["src/lora.hpp + lora_kernels.hpp"]
    Engine -->|"HipGraphSlot"| HipGraph["src/hip_graph_slot.hpp + sampling_kernels.hpp"]

    Cache -->|"SlabAllocator 256B"| L1["L1 HBM2 VRAM Pool (kv_scatter_gather_planes)"]
    Cache -->|"PinnedHostPool / Pageable + LZ4"| L2["L2 Host DDR4 RAM (Coalesced PCIe DMA)"]
    Engine -->|"WeightUpload (1 FD + pread + EVP_sha256)"| Cnt[".local/glimmer-target.mi50 (+ assistant.mi50)"]
```

---

## 2. Bản đồ module và ranh giới kiến trúc hiện tại

Sau đợt tái cấu trúc làm sâu module (deep modules), toàn bộ logic lập lịch, quy hoạch bộ nhớ và điều phối phiên đều có thể kiểm thử độc lập trên host CPU qua CTest mà không cần GPU.

### 2.1. Core C++20/HIP Engine (`src/`)

| Nhóm | Tệp nguồn | Vai trò chính |
|---|---|---|
| **Hợp đồng & Quy hoạch** | `src/plan.hpp`, `src/workspace.hpp`, `src/device.hpp`, `src/hip_bench.hpp` | Hằng số model (`window=2048`, `max_context=1M`, `vocab=202048`, `eos=200001`, `eot=200008`); quy hoạch offset VRAM `WorkspacePlan` + `ExtraVramBudget` chống tràn số; kiểm tra phần cứng `require_mi50()`; RAII `Buffer`, `PinnedBuffer`, `Stream`, `Event`. |
| **W4A8 Layout & GEMM/GEMV** | `src/w4_layout.hpp`, `src/a8.hpp`, `src/dispatch_gemm.hpp`, `src/gemm.hpp`, `src/gemv.hpp`, `src/norm_a8.hpp`, `src/swiglu_a8.hpp` | Thư viện thống nhất `W4Layout` (`Params`, `weight_group<128>`, `unpack_word`, `lane_dot`, `repack_w4_projection`); bộ chọn kernel `ProjectionPlan`; các kernel `interleaved_gemv`, `gemm_splitg_smallm`, `small_m_gemm`, `gemm_prefill`, `launch_gate_swiglu`; RMSNorm + A8 và SwiGLU + A8 gộp. |
| **Attention & KV Q4** | `src/attention.hpp`, `src/attention_kernels.hpp`, `src/prefill_attention.hpp`, `src/wave_attention.hpp`, `src/kv_q4_kernels.hpp`, `src/gqa_tile_q4.hpp`, `src/sparse_attention.hpp`, `src/sparse_audit.hpp` | Bộ lập lịch thuần host `AttentionPolicy` & `next_attention_step()`; QK norm, bảng RoPE FP64 tính sẵn, SWA ring FP16; Global Q4 KV (`KvQ4Group`, 20 B/32 phần tử); FA2 prefill (`TileQ=4`), Wave64 decode/verify, Invariant Octave Segments và Block-Sparse Global prefill. |
| **LM Head, Sampling & Graph** | `src/lm_head_kernels.hpp`, `src/sampling_kernels.hpp`, `src/hip_graph_slot.hpp` | Chiếu vocab `202.048` đệm `202.112` hàng (`kPaddedVocab`), `VerifyArgmaxStore`, greedy 2-stage (4 byte D2H), sampler full-vocab temperature/`top_p` không spill chụp được trong HIP Graph (`full_vocab_pick_stage2`), `decode_step_epilogue`, wrapper RAII `HipGraphSlot`. |
| **Speculative & DFlash-2** | `src/speculative_scheduler.hpp`, `src/spec_sampling.hpp`, `src/dflash.hpp`, `src/dflash_kernels.hpp`, `src/w4a16_kernels.hpp` | Bộ lập lịch `SpeculativeScheduler` (`AdaptiveDraftPolicy`, `PromptLookup`, `DraftCosts`, `SpeculativeDriverPort`); lấy mẫu suy đoán P20 `src/spec_sampling.hpp` (`ADR-0004`); drafter 5 lớp W4A16/BF16 `DFlashDrafter` (`w4a16_splitg_fdot2`, `CandidateSelector` top-16, HIP Graph `graphs_[3][6]`). |
| **Native Vision & GPU LoRA** | `src/vision.hpp`, `src/vision_layout.hpp`, `src/vision_attention.hpp`, `src/vision_a8.hpp`, `src/lora.hpp`, `src/lora_kernels.hpp` | Bộ mã hóa ảnh 50 lớp lưới động 28×28 (`glimmer-vision.mi50`, tùy chọn `--vision-a8` W4A8/W8A8); bộ nạp LoRA GGUF/PEFT kiểm SHA-256 ghim sẵn (`AtomicChat`, `mrfakename`, `meepen`), pre-transpose `B`, kernel FP32 Split-K v2 Wave64 zero-LDS (`lora_a_proj_splitk_kernel`, `lora_b_add_splitk_kernel`, `embed_lookup_lora_norm`). |
| **Container, I/O, Trace & Session Cache** | `src/container.hpp`, `src/weight_upload.hpp`, `src/inference_trace.hpp`, `src/layer_trace.hpp`, `src/prefix.hpp`, `src/vram_pool.hpp`, `src/session_cache.hpp`, `src/kv_transfer.hpp`, `src/session_coordinator.hpp`, `src/verify_cache.hpp` | Reader `.mi50` v1 kiểm SHA-256; nạp đa luồng 1 FD `pread()` + `O_DIRECT` + OpenSSL `EVP_sha256`; trace thời gian từng layer bằng HIP events (`--trace`); `PrefixState` có `ring_watermark_`; `SlabAllocator` 256 B; `SessionCache` Radix LRU L1/L2 qua `KvTierPort`; `KvTransfer` coalesced DMA; `SessionCoordinator` & codec JSONL `--serve`. |
| **Engine & Entry Points** | `src/engine.hpp`, `src/muse_run.hip.cpp` | `MuseEngine` (đồ thị 52 lớp, `DecodeGraphKey`, quản lý prefix/LoRA/DFlash) và binary CLI/serve chính `muse-run`. |
| **Microbenchmarks & CPU Ref** | `src/probe.hip.cpp`, `src/unpack.hip.cpp`, `src/norm.hip.cpp`, `src/swiglu.hip.cpp`, `src/gemm.hip.cpp`, `src/attention.hip.cpp`, `src/kv_q4.hip.cpp`, `src/lm_head.hip.cpp`, `src/w4a16.hip.cpp`, `src/check_norm.cpp`, `src/check_swiglu.cpp`, `src/reference.cpp` | 9 binary kiểm chứng/đo kernel HIP độc lập, 2 binary đối chiếu host CPU và thư viện chia sẻ OpenMP `libmuse-reference.so`. |

### 2.2. Python Gateway, Converter và Công cụ vận hành (`tools/`)

| Nhóm | Tệp nguồn | Vai trò chính |
|---|---|---|
| **HTTP Gateway, Launcher & UI** | `tools/server.py`, `tools/serve_backend.py`, `tools/serve_mux.py`, `tools/atem.py`, `tools/vision.py`, `tools/sampling.py`, `tools/dashboard.py`, `tools/dashboard.html`, `tools/serve.sh` | FastAPI OpenAI-compatible (`/v1/chat/completions`, `/v1/responses`, `/v1/models`), `GenerationBackend` protocol (`MuseServeBackend` & `InMemoryBackend`), `ServeMux` điều phối 1–3 slot đồng thời (`ADR-0005`), template Meta ATEM + parser tool calls/reasoning, xử lý ảnh PNG/JPEG lưới 28×28, dashboard offline `/dashboard`, và launcher 256K `tools/serve.sh` (hỗ trợ `-m`/`-hf`). |
| **CLI Tương tác, Phân giải Model & Logging** | `tools/chat.py`, `tools/inference_log.py`, `tools/trace_summary.py`, `tools/model_dir.py` | Giao diện dòng lệnh một lượt hoặc `--interactive` (giữ phiên qua `muse-run --serve`), phân giải model kiểu `llama.cpp` từ thư mục/tệp local (`-m/--model`) hoặc Hugging Face Hub (`-hf/--hf-repo`), ghi log JSONL quay vòng `.local/logs/inference.jsonl` và xếp hạng thời gian GPU từng layer (`INFERENCE_LOGGING.md`). |
| **Tải, Chuyển đổi & Kiểm toán** | `tools/target.json`, `tools/assistant.json`, `tools/fetch_target.py`, `tools/fetch_assistant.py`, `tools/checkpoint.py`, `tools/convert.py`, `tools/convert_assistant.py`, `tools/convert_vision.py`, `tools/container.py`, `tools/audit_artifact.py`, `tools/check_meta.py`, `tools/check_tokenizer.py` | Manifest ghim revision/SHA-256, tải shard từ Hugging Face, đóng gói `.mi50` v1 nguyên tử (atomic) cho target/assistant/vision và kiểm toán đảo ngược từng byte với safetensors nguồn. |
| **Toán học & Tham chiếu CPU** | `tools/quant.py`, `tools/decode.py`, `tools/rows.py`, `tools/kv.py`, `tools/reference.py`, `tools/dflash_ref.py`, `tools/adapters.py`, `tools/trace.py`, `tools/score.py` | Tham chiếu CPU bit-exact cho W4A8 `grouped`, Q4 KV, trace 52 lớp, DFlash-2 BF16 NumPy, parser LoRA GGUF/PEFT và tính KL/cosine/top-1. |
| **Cổng kiểm định & Telemetry** | `tools/check-isa.sh`, `tools/verify_optimization_gates.py`, `tools/mi50_telemetry.py`, `tools/verify_gpu_trace.py`, `tools/eval_attention_quality.py`, `tools/eval_lora_gpu.py` | Kiểm tra tĩnh ISA `gfx906` Wave64/zero-spill, giám sát xung nhịp/công suất/nhiệt/RAS ECC fail-closed, đối chiếu trace GPU 52 lớp và cổng chất lượng holdout/needle. |

---

## 3. Các quyết định kỹ thuật cốt lõi

### 3.1. Chốt nhánh `grouped` W4A8 và Global Q4 KV mặc định (`ADR-0001`)
- **Bảo toàn trọng số Meta QAT:** Trọng số nền lấy từ `meta-models/Muse-Glimmer-1.5-30B-INT4` tại revision `a40eef960bfbb0afd41ced4ba1fc168f46d968bf` (3 shard text `14.364.686.336` byte $\approx 13,38$ GiB; shard 4 vision tùy chọn qua `tools/convert_vision.py` → `glimmer-vision.mi50`, `src/vision*.hpp`, `tools/vision.py`, `tools/bench_vision.py`, `--vision*`). Converter chỉ đổi thứ tự nibble/hàng cho Wave64, tuyệt đối không tìm lại scale/offset hay re-quantize.
- **Một đường thực thi duy nhất:** `muse-run` chỉ chấp nhận `--mode grouped` (sử dụng `v_dot4_i32_i8`). Toàn bộ nhánh thử nghiệm cũ (`meta`, `bf16_lut`, `grouped_row`, `row_split_meta`) đã bị loại bỏ.
- **Global Q4 KV mặc định (`--kv-mode q4`):** Khớp đúng recipe QAT của Meta: 39 lớp local SWA giữ FP16 (`512 B/tok` mỗi lớp cho K+V), 13 lớp global (`i % 4 == 3`) dùng Q4 nhóm 32 (`160 B/tok` mỗi lớp cho K+V). Giảm dung lượng VRAM tại 1M token từ `27.806 MiB` (FP16) xuống `18.654 MiB` (tiết kiệm `9.152 MiB`), giữ nguyên tùy chọn `--kv-mode fp16` để đối chứng.

### 3.2. Tính xác định số học (Determinism) và ranh giới `--adaptive-split-k`
- Toàn bộ đơn vị tính toán biên dịch với `-ffp-contract=off` để ngăn FMA contraction làm lệch thứ tự cộng dấu phẩy động.
- **Chế độ mặc định (fixed schedule):** Giữ nguyên thứ tự cộng FP32 cố định (SWA 1 split, Global chia theo đoạn `2.048` khóa), khớp 100% trace CPU 52 lớp qua `tools/verify_gpu_trace.py`.
- **Chế độ hiệu năng (`--adaptive-split-k`):** Chỉ bật khi người dùng truyền cờ tường minh. Khi bật, hệ thống dùng Wave64 split-K attention, FlashAttention-2 prefill (`TileQ=4`), Invariant Octave Segments từ `pos >= 16384`, và cho phép các cờ phụ `--inv-compact`, `--fuse-gate-up`, `--sparse-prefill`.
- **Bất biến xác minh (Verify Invariance):** Khi xác minh block suy đoán (DFlash-2 hoặc Prompt Lookup), target **không dùng FA2 prefill** (vốn từng gây lệch token greedy thứ 3 tại 256K) mà chạy đúng lịch attention của decode M=1 (`wave_attention_verify` hoặc `Fa2Inv` theo đoạn cố định lũy thừa 2), đảm bảo `greedy_exact_match` với target chạy đơn.

### 3.3. Kỷ luật kernel `gfx906` trên ROCm 7.14
- Mọi kernel trong tất cả 13 đơn vị HIP đã được kiểm toán ISA (10 binary HIP chính + `spec-sampling-test`, `bench-dflash-context`, `bench-vision`) phải vượt qua `./tools/check-isa.sh`:
  - Kiến trúc `gfx906`, `wavefront_size == 64`.
  - `private_segment_fixed_size == 0`, `uses_dynamic_stack == false`, `vgpr_spill_count == 0` ở mọi kernel; `sgpr_spill_count == 0` trong `muse_run` và 11 đơn vị khác ngoài `gemm`. SGPR spill allowlist duy nhất là benchmark `small_m_gemm<16> <= 65`, giới hạn chặt chẽ trong đơn vị `gemm` (`check-isa.sh`).
  - Kiểm tra chặt chẽ các kernel thực tế được triển khai có mặt trong `muse_run.metadata`, đồng thời **cấm rò rỉ** các kernel chỉ dùng benchmark (`wave_attention<__half, 2|4, true>`, `prefill_attention<..., true>`, `gqa_tile_attention_q4`) vào binary `muse_run`.
- Tối ưu hóa đặc thù ROCm 7.14: căn `__launch_bounds__` khớp `amdgpu_waves_per_eu` để tránh cảnh báo bộ lập lịch, dùng `bound_ctrl` trên lệnh DPP, phát lệnh `v_pk_fma_f16` qua `__builtin_elementwise_fma`, thay thế shuffle tốn chu kỳ ở `w4a16`/`kv_q4` bằng DPP/`ds_swizzle`, và tính trước bảng tần số RoPE FP64 (`off_rope_freq`, 64 phần tử) ngay khi khởi tạo workspace thay vì tính `pow`/`sin`/`cos` lặp lại trên từng token.

### 3.4. Lưu trữ `.mi50` v1 kết hợp nạp song song (`ADR-0003`)
- Phân rã khởi động cho thấy bước GPU repack `weight_group<128>` chỉ tốn `~82 ms`, trong khi nút thắt thật nằm ở `open` lặp lại 629 lần và SHA-256 đơn luồng.
- Do đó, hệ thống giữ định dạng `.mi50` v1 ổn định và tối ưu trực tiếp bộ nạp (`src/weight_upload.hpp`): mở **1 file descriptor POSIX**, dùng **4 luồng đọc `pread()` song song** vào bộ đệm pinned, dùng **OpenSSL `EVP_sha256`** khi có `libcrypto` (`MUSE_OPENSSL=1`), và hỗ trợ `--direct-io` tự căn biên 4096 byte tránh `EINVAL` trên tensor căn 256 byte.
- Kết quả trên NVMe: `warm_no_sha = 2,72 s`, `warm_sha = 6,76 s` (`12,6×` nhanh hơn `84,96 s` cũ), `cold --direct-io = 9,93 s` (`1,65 GB/s`, đạt `92%` trần ổ NVMe). Định dạng `.mi50` v2 trong `ADR-0003` tiếp tục ở trạng thái đề xuất (tạm hoãn).

### 3.5. Phân tầng KV Session Cache L1/L2 và multi-slot (`ADR-0002`, `ADR-0005`)
- Một tiến trình `muse-run --serve` giữ một bộ trọng số. `tools/serve.sh` mặc định S=3 ở 256K. Các kích thước khác và CLI trực tiếp mặc định S=1. Chế độ [P21](adr/ADR-0005-multi-request.md) hỗ trợ 2–3 phiên với KV và DFlash độc lập. Trước khi cấp L1, planner trừ KV bổ sung, dự phòng graph, bộ đệm verify và logits từng slot.
- Gateway dùng một reader và một writer, định tuyến qua handle nội bộ. Luồng của từng slot giữ trạng thái qua nhiều lượt sở hữu cùng stream HIP. Scheduler gom các đoạn decode/verify đã sẵn sàng, gộp projection và LM head, tách attention theo vị trí và vùng KV. Phiên chờ ACK lâu nhường lượt cho phiên khác.
- Tận dụng `~17,5 GiB` HBM2 dư ở cấu hình chuẩn bằng **L1 HBM2 Session Pool** (`--kv-cache-vram-mib`), quản lý chung bằng `SlabAllocator` 256-byte coalescing. Khi L1 đầy, block LRU tự động giáng cấp (demote) xuống **L2 Host RAM** (ưu tiên `PinnedHostPool` tối đa `2 GiB` zero-memcpy DMA, tự dự phòng về pageable `std::vector` + tùy chọn nén `lz4` khi tiết kiệm `>= 5%`).
- `KvTransfer` gom nhiều block vào `KvBlockBatch` (tối đa 32 block/lô) và chạy kernel `kv_scatter_gather_planes_kernel` có xoay chunk theo `(plane * 7 + block * 13) % nchunks` để tránh hiện tượng HBM2 partition camping — đẩy tốc độ D2D lên `~726,75 GB/s` (khôi phục 8K trên L1 mất `~0,5 ms`, trên L2 RAM mất `~9,86 ms` tại `11,75 GB/s`, nhanh gấp `3,06×` cơ chế cũ).

### 3.6. Cô lập DFlash-2, LoRA và bảo mật Gateway
- **DFlash-2** giữ hoàn toàn W4A16/BF16, không áp lượng tử A8, mặc định chỉ bật cho greedy, có thể bật sampling theo [ADR-0004](adr/ADR-0004-dflash-sampling.md). Khi có LoRA, drafter không nạp ma trận LoRA nhưng vẫn nhận tap từ target đã gắn LoRA; quyết định chấp nhận token luôn do target nắm giữ.
- **LoRA** được mã hóa vào cả `PrefixKey` lẫn `DecodeGraphKey` (`lora` pointer + `lora_sha256` + `lora_scale`). Khi tắt hoặc `strength == 0`, đường chạy không phát sinh bất kỳ kernel phụ nào.
- **Gateway (`tools/server.py`)** áp dụng nguyên tắc bảo mật mặc định đóng: CORS tắt mặc định (chỉ mở khi truyền `--cors-origin`), xác thực API key bằng so sánh thời gian hằng (constant-time) ánh xạ sang `workspace_id`, cách ly hoàn toàn KV cache và lịch sử `/v1/responses` giữa các workspace, yêu cầu xác thực trên `/dashboard/api/state` và `/dashboard/api/stream`, giới hạn cứng body `16 MiB`, hàng đợi `32` request và tối đa `8` luồng SSE dashboard đồng thời.

### 3.7. Tổng hợp Quyết định kỹ thuật, Lý do lựa chọn & Các phương án đã bác bỏ (kèm số đo MI50)

| Lĩnh vực | Quyết định đã chốt | Lý do kỹ thuật & Bằng chứng thực đo trên MI50 | Phương án đã thử và bác bỏ / giữ opt-in |
|---|---|---|---|
| **Lượng tử trọng số & KV (`ADR-0001`)** | `grouped` W4A8 (`v_dot4_i32_i8`) + Global Q4 KV (`160 B/tok`) + SWA FP16 (`512 B/tok`). | Bảo toàn nguyên vẹn QAT Meta (không re-quantize), chứa **1M token trong `18,65 GiB`** VRAM (tiết kiệm `9,15 GiB` so với FP16), đạt `44,1 tok/s` decode ngắn và `597,1 tok/s` `pp512` (`+29%..+58%` so với `llama.cpp` `Q4_0`). | Loại bỏ các nhánh `meta`, `bf16_lut`, `grouped_row`, `row_split_meta`. |
| **Occupancy GEMM prefill (`P12`)** | Tile `64×64` XOR-swizzle ở **`84 VGPR` (`12 waves/CU`)**. | Triệt sạch `LDSBankConflict` (`8,18 → 0,00`), tăng `v_dot4` (`49,1% → 65,4%`) và `VALUBusy` (`77,3% → 85,6%`), giảm tổng GPU 32K xuống `1.270,7 ms` (`1,366×` nhanh hơn `llama.cpp`). | Bác bỏ `<= 64 VGPR` / `16 waves/CU` (`62 VGPR` chậm hơn: `841,15 ms` vs `802,25 ms`), `64×32_2×2` (`16,8 TOPS`) và `64×128`. |
| **Attention ngữ cảnh dài (`P15`)** | FlashAttention-2 `TileQ=4` (`16 waves/CU`) + **Invariant Octave Segments (`Fa2Inv`)** cho `pos >= 16K`. | Giữ nguyên biên segment giữa decode `M=1` và verify `M<=16` (`105/105` bit-exact, `8/8 greedy_exact` ở 128K/256K), đẩy hybrid 256K từ `30,2 → 39,5 tok/s`, recall `9/9` ở 128K. | Bác bỏ register K/V prefetch (`VGPR 62→93`, chậm `533→616 µs` ở 128K) và `TileQ=8`. Giữ `--qk-int8` (`+3,2%`, KL `0,0124`) và `--sparse-prefill` (`+64–70%`, KL `0,026–0,096`) ở chế độ opt-in. |
| **Lưu trữ `.mi50` & Khởi động (`ADR-0003`)** | Giữ `.mi50` v1 + 1 FD `pread()` 4 luồng + `O_DIRECT` + OpenSSL `EVP_sha256`. | GPU repack chỉ tốn `82 ms`; tối ưu I/O + SHA giảm nạp ấm từ `84,96 s → 6,76 s` (`12,6×`) và đọc lạnh `--direct-io` còn `9,93 s` (`92%` trần NVMe). | Tạm hoãn `.mi50` v2 để giữ tương thích artifact cho mức lợi chỉ `82 ms`. |
| **KV Session Cache (`ADR-0002`, `ADR-0005`)** | L1 HBM2 VRAM (`SlabAllocator` 256 B) + L2 Pinned RAM (`2 GiB`) + chế độ `native`, 1–3 slot. | Khôi phục 8K trên L1 mất `0,50–0,57 ms` (`726,75 GB/s` D2D nhờ xoay chunk chống HBM2 partition camping), trên L2 mất `9,86 ms` (`11,75 GB/s`, `3,06×` nhanh hơn cũ); tối đa 3 phiên DFlash đồng thời dùng chung một bản trọng số qua `ServeMux`. | Không bật `lz4` mặc định (hiếm khi nén `>= 5%` trên Q4 KV); `--batch-slots 1` cho phép quay về chế độ tuần tự. |
| **DFlash-2 Sampling (`ADR-0004`, `P20`)** | Giữ drafter W4A16/BF16 tách biệt target A8/LoRA; CLI/gateway giữ `--spec-draft-sampling off` mặc định, launcher 256K `tools/serve.sh` chọn `probabilistic` block 4. | Ở 256K kèm LoRA `mrfakename 0,75`, `Probabilistic 4` đạt `48,4 tok/s` và `Auto` đạt `39,3 tok/s` (vs target `27,4 tok/s`, `+43–77%`); `Sample-and-Match` khớp `640/640` ID target. | Bác bỏ bật mặc định `--draft-policy cost` (chậm hơn `adaptive` `+4,54%` trên prompt ngắn); giữ `off` trên CLI/gateway trực tiếp cho đến khi hoàn tất kiểm định phân phối holdout. |

---

## 4. Mô hình toán học và Pipeline tính toán

### 4.1. Cấu trúc mạng Target (52 lớp)

| Tham số kiến trúc | Giá trị | Ghi chú |
|---|---|---|
| Số lớp Transformer | `52` (`0..51`) | `39` lớp local SWA (`i % 4 != 3`, cửa sổ `2048`, RoPE `theta = 500000.0`); `13` lớp global (`i % 4 == 3`, NoPE, toàn bộ prefix). |
| Kích thước ẩn / FFN / Vocab | `hidden = 6656`, `FFN = 19968`, `vocab = 202048` | `lm_head` đệm 64 hàng 0 trên VRAM thành `kPaddedVocab = 202112` để chia hết cho `128`. |
| Đầu Attention (GQA) | `32` Q heads, `2` KV heads, `head_dim = 128` | Tỷ lệ GQA `16:1`; Q có thêm cổng `gate` nhân `sigmoid(gate)` trước `o_proj`. |
| Các ma trận trọng số W4 | `qkvg [8704, 6656]`, `o [6656, 4096]`, `gate_up [39936, 6656]`, `down [6656, 19968]`, `embed/lm_head [202048, 6656]` | Tổng 418 ma trận gốc (`1463` tensor), gộp còn `629` mục trong `.mi50` v1 (`210` codes + `210` meta + `209` BF16 norm). |
| Chuẩn hóa & Hệ số | RMSNorm `1 + weight` (4 norm/block), `weight` (final norm); `eps = 1e-5` (pre/qk/embed/final), `1e-8` (post-norm) | Q scale sau QK norm: `3.87`; LM head output multiplier: `0.19611613513818404`; logit softcap: `20.0 * tanh(x / 20.0)`. |
| Token đặc biệt | `BOS = 200000`, `EOS = 200001`, `EOT = 200008` | Dừng sinh ngay khi chạm `EOS`, `EOT`, `max_tokens` hoặc `stop` string. |

### 4.2. Hợp đồng số học W4A8 (`grouped`) và Repack `weight_group<128>`
- **Mã hóa W4 (`fractional_q4`):** Mỗi hàng trọng số chia thành nhóm `256` cột (`groups = K / 256`: `16` cho `o`, `26` cho `qkvg`/`gate_up`/`head`, `78` cho `down`). Mỗi nhóm chiếm `128 B` mã INT4 (`32` từ 32-bit, trong mỗi từ byte `i` chứa `q[i] | (q[i+4] << 4)`) và `4 B` metadata `Params{fp16 scale, fp16 offset}`.
- **Lượng tử hóa A8 động theo token:**
  $$s_x = \text{fp16}\!\left(\max\!\left(\frac{\max_j |x_j|}{127},\; 2^{-24}\right)\right), \quad a_j = \text{clamp}\!\left(\text{round\_to\_even}\!\left(\frac{x_j}{s_x}\right), -127, 127\right)$$
  Mỗi nhóm 256 phần tử tính đồng thời tổng mã nguyên $S_g = \sum_{j \in g} a_j \in \text{INT32}$ để tái sử dụng cho mọi hàng trọng số.
- **Tích vô hướng `grouped`:**
  $$y = s_x \cdot \sum_{g=0}^{G-1} \text{scale}_g \cdot \left(\underbrace{\sum_{j \in g} q_{g,j} a_{g,j}}_{\text{v\_dot4\_i32\_i8}} + \text{offset}_g \cdot S_g\right)$$
  Tổng ngoài nhóm tích lũy bằng FP32 tuần tự theo `g`.
- **Hoán vị bộ nhớ trên VRAM (`weight_group<128>`):** Khi nạp xong `.mi50` v1, `repack_w4_projection` chuyển nhóm `(row, g)` về chỉ số `(row / 128) * (128 * G) + g * 128 + (row % 128)` để các lane trong cùng Wave64 đọc các hàng liền kề đạt coalesced 128-bit load. Decode, verify và prefill dùng chung một bản trọng số duy nhất trên VRAM.

### 4.3. Bảng điều phối phép chiếu (`ProjectionPlan` — `src/dispatch_gemm.hpp`)

Với ma trận đã repack (`Rows = 128`) và con trỏ A8 căn 16 byte, `plan_projection(m, n, k)` quyết định chuỗi kernel tối đa 3 đoạn (segment) như sau:

| Điều kiện số hàng `M` | Kernel được chọn | Đặc điểm phần cứng & lý do |
|---|---|---|
| `M >= 64` và `M % 64 <= 32` | `Prefill64x64Full` cho phần bội 64, xử lý phần dư riêng | Tách phần dư nhỏ rẻ hơn chạy cả tile 64×64 có kiểm tra biên; tile đầy đủ tắt kiểm tra biên. |
| `M >= 64` và `M % 64 > 32` (hoặc `33..63`) | `Prefill64x64` (`kFastSwiz64`, XOR-swizzle LDS) | `16 KiB` LDS, `84 VGPR` (`12 waves/CU`), `0` bank conflict, grid đặt trục X theo token để tái sử dụng trọng số trong L2. |
| `M % 64 == 0` với `--fuse-gate-up` (target prefill, không LoRA) | `launch_gate_swiglu` (`gemm_prefill<64,64,4,4,...,FusedSwiGLU=true>`) | Gộp phép chiếu `gate_up [39936, 6656]` với SwiGLU ngay trong register trước khi ghi `z`, giảm mạnh lưu lượng HBM2. |
| `M ∈ [19, 32]` | `Prefill32x64` | Tile cân bằng occupancy cho lô trung bình. |
| `M ∈ {17, 18}` | `Prefill16x32` (16 hàng) + `InterleavedGemv` (1–2 hàng) | Rẻ hơn một launch `32x64` lãng phí gần nửa tile. |
| `M ∈ [9, 16]` (`N % 32 == 0`) | `SplitGSmallM16_2Bar` (`gate_up`) / `SplitGSmallM16_1Bar` (`qkvg`/`o`/`down`) | Tối ưu riêng cho DFlash-2 verify `M=16`; giảm đồng bộ bằng double-buffered LDS (`OneBarrier`), bit-exact `memcmp == 0`. |
| `M ∈ [5, 8]` (`N % 32 == 0`) | `SplitGSmallM8_Pf` (`o`, `gate_up`) / `SplitGSmallM8_NoPf` (`qkvg`, `down`) | Tối ưu riêng cho DFlash-2 verify `M=8`. |
| `M == 4` (`N % 32 == 0`) | `SplitGSmallM4_1Bar` | Tối ưu cho DFlash-2 verify `M=4`. |
| `M ∈ [1, 3]` | `InterleavedGemv<Groups, M>` | `o_proj` (`Groups=16`) dùng 16 lane/hàng (tính song song 2 nhóm rồi cộng đúng thứ tự gốc bằng DPP `0x108`); các lớp khác dùng 8 lane/hàng. |
| Fallback (chưa repack hoặc A8 lệch căn 16 B) | `SmallM2Lds` / `SmallM4Lds` / `Prefill8x16..64x64` / `gemm_ref` | Bảo toàn tính đúng cho microbenchmark và các trường hợp biên. |

### 4.4. Attention, Global Q4 KV và bộ lập lịch `AttentionPlan` (`src/attention.hpp`)

- **Cấu trúc Global Q4 KV (`src/kv_q4_kernels.hpp`):** Mỗi nhóm 32 chiều được lượng tử hóa tuyến tính vào `KvQ4Group` đúng `20 byte` (`uint32_t codes[4]` + `uint16_t scale_bits` + `uint16_t offset_bits`), tức `4 nhóm × 20 B × 2 KV heads = 160 B/token` cho mỗi mặt phẳng K hoặc V (so với `512 B/token` ở FP16). Hàm lượng tử hóa có bảo vệ chống tràn FP16 offset (`min_s_for_offset = |lo| / 65000.0`) và kẹp giá trị không hữu hạn (`NaN`/`Inf` → `0`).
- **Lịch Split-K trong `adaptive_splits(pos, global_q4, inv_shift)`:**

| Khoảng vị trí `pos` | SWA Local Splits | Global Splits (`FP16`) | Global Splits (`GlobalQ4`) | Ghi chú |
|---|---:|---:|---:|---|
| `< 32` | `1` | `1` | `1` | Đường đơn, không cần reduce |
| `32 .. 511` | `4` | `4` | `4` | Khi `splits == 4` và LoRA tắt, dùng `attention_reduce_a8` gộp reduce + gate + A8 trong 1 block 1024 luồng |
| `512 .. 1023` | `8` | `8` | `8` | Wave64 1 Q-head/wave |
| `1024 .. 2047` | `16` | `16` | `16` | SWA bắt đầu chia sẻ K/V cho 2 Q-head/wave |
| `2048 .. 4095` | `32` | `32` | `32` | SWA bão hòa ở 32 split (cửa sổ 2048) |
| `4096 .. 16383` | `32` | `64` | `64` | Global Q4 chia sẻ K/V cho 2 Q-head/wave |
| `>= 16384` | `32` | `128` (`<64K`), `256` (`<256K`), `512` (`>=256K`) | `2^inv_shift` (`128` nếu `--inv-shift 7`, `256` mặc định với `8`, `512` với `9`), độ dài mỗi segment `seg_keys = 2^(bit_width(pos+1) - inv_shift)` | **Invariant Octave Segments (`Fa2Inv`)**: giữ biên segment bất biến giữa decode `M=1` và verify `M<=16`. Bật `--inv-compact` để cắt các tile Wave64 trống ở đầu mỗi octave. |

- **Prefill Attention:**
  - Mặc định (fixed): `ordered_attention` giữ thứ tự giảm tổng cố định (`1` split SWA, `pos/2048 + 1` split Global).
  - Bật `--adaptive-split-k` (`m >= 16`): FlashAttention-2 `prefill_attention_fa2_s` (`TileQ=4`, `Block=512`, `16 waves/CU`, `62–63 VGPR`, `0` spill, `TileK=64` cho `m >= 128` và `TileK=32` cho `16 <= m < 128`, dùng `v_exp_f32` và DPP `dpp_sum_8` không LDS).
  - Bật thêm `--sparse-prefill <K|adaptive>` (chỉ trên Global Q4, `pos >= 16384`, `m >= 128`, `capacity <= 262144`, `chunk <= 512`): chọn top-K block 64-token (`kSparseSplits = 8`, luôn giữ bắt buộc block sink + 8 block recent + block hiện tại), với chế độ `adaptive` chọn ngân sách `128` (`<32K`), `192` (`<64K`), `256` (`>=64K`). Các lớp đặt bit `1` trong `--sparse-dense-mask` vẫn chạy dense.
- **Reducer:** `select_attention_reducer()` chọn `FusedA8` (decode M=1, `splits == 4`, không LoRA), `Long` (decode M=1, `splits >= 256` và chia hết 64), hoặc `Short` cho các trường hợp còn lại.

### 4.5. DFlash-2 Speculative Drafter W4A16/BF16 & `SpeculativeScheduler`
- **Kiến trúc drafter (`src/dflash.hpp`):** Revision `1966a87abdb368b106ae19d1382667ecf6d0b928`, `5` lớp Transformer (`32 Q : 8 KV`, `head_dim=128`, cửa sổ SWA BF16 `2048`, `107` section trong `.local/glimmer-assistant.mi50`), dùng chung trực tiếp `embed_tokens` và `lm_head` VRAM của target (tốn thêm `~1,8 GiB` trọng số + `40 MiB` KV ring + `~15 MiB` scratch).
- **Cơ chế hoạt động:**
  1. Thu 5 tầng đặc trưng (taps) từ target sau các lớp `0, 12, 24, 36, 48` (`5 × 6656 = 33.280` chiều), chiếu vào không gian ẩn qua `fc` và ghi vào SWA ring BF16 của assistant (`commit_context`, batch `64`).
  2. Khi sinh draft khối `B ∈ {4, 8, 16}` (vị trí 0 là token neo, các vị trí `1..B-1` điền `kMaskTokenId = 201818`), chạy 5 lớp W4A16 repacked (`w4a16_splitg_fdot2`, `16 waves/CU`, dùng `FastF16Dequant` `0x64006400` trên đường suy luận nóng và exact-BF16 trên đường trace/commit), dynamic 2-tap grouped conv (`conv_proj_dim = 1664`), GQA-4 `fdot2` split-K, và `CandidateSelector` top-16 (rank `256`) bằng 3 kernel song song (`dflash_topk_stage1`, `dflash_topk_stage2_merge`, `dflash_selector_walk`). Toàn bộ pha draft được chụp trong mảng HIP Graph `graphs_[3][6]` theo `(block_size, splits, probabilistic)`.
  3. Với greedy, target xác minh khối `B` token trong 1 lượt forward với `VerifyArgmaxStore` (bỏ ghi `12,9 MiB` logits đầy đủ), khớp prefix, khôi phục các slot SWA bị ghi thừa qua `dflash_restore_swa_slots_kernel` và gọi `PrefixState::rollback_restored_ring`.
  4. Với sampling, target ghi logits theo hàng vào workspace dùng chung. `src/sampling_kernels.hpp` lọc Top-K, Top-P theo thứ tự FP32 của target. `src/spec_sampling.hpp` chuẩn bị RNG, tính phần dư trên Wave64 và tìm prefix khớp. Host nhận tối đa 16 ID và một số đếm (68 byte), rồi commit RNG và KV theo số token phát. Chỉ token trước vị trí dự đoán cuối cùng đã đi qua forward.
- **Bộ lập lịch `SpeculativeScheduler` (`src/speculative_scheduler.hpp`):**
  - **`AdaptiveDraftPolicy` (mặc định khi `--draft-block adaptive`):** Theo dõi tỷ lệ chấp nhận qua EMA (`alpha = 0.35`, khởi tạo `0.45`, giữ tối thiểu 2 chu kỳ trước khi đổi bậc):
    - `16 → 8` khi `ema < 0.20`; `8 → 4` khi `ema < 0.24`, `8 → 16` khi `ema >= 0.52`;
    - `4 → bypass` (8 bước decode đơn lẻ) khi `ema < 0.18`, `4 → 8` khi `ema >= 0.55`.
  - **Short-tail & capacity guards:** Khi số token cần sinh còn lại `<= 2`, chạy decode đơn (tránh lãng phí 1 chu kỳ draft); `<= 3` kẹp block `<= 4`; `<= 7` kẹp block `<= 8`.
  - **`PromptLookup` (`--prompt-lookup`):** Chỉ mục băm 4 độ dài n-gram `{32, 16, 8, 4}` (giới hạn duyệt tối đa `128` bước/bucket để chống suy thoái O(N)), đề xuất tối đa 15 token từ ngữ cảnh đã thấy.
  - **`DraftCosts` (`--draft-policy cost`):** Chia 6 bucket ngữ cảnh (`<32K, <64K, <128K, <256K, <512K, >=512K`), hiệu chỉnh chi phí `ms/emitted_token` cho từng nguồn (`Target`, `Lookup`, `Assistant`) × kích thước khối `{4, 8, 16}`, chuyển nguồn khi nhanh hơn tối thiểu 5% và bypass 16 bước nếu 2 lần liên tiếp chậm hơn target.
  - **Bỏ qua prefill hết hạn (`expired_assistant_prefix`):** Trong `--serve`, assistant bỏ qua các chunk chắc chắn trôi khỏi cửa sổ `2048` trước mốc checkpoint tiếp theo (`CheckpointCadence`), giữ nguyên vị trí RoPE tuyệt đối và chỉ ghi nhận vào `dflash_skipped_prefill_tokens`.

### 4.6. GPU LoRA tùy chọn (`src/lora.hpp`, `src/lora_kernels.hpp`)
- Hỗ trợ 3 adapter đã ghim SHA-256 (tắt mặc định):
  - `AtomicChat`: GGUF rank `1`, `alpha = 1.0`, có `embed_tokens` delta (`8,62 MB`).
  - `mrfakename`: GGUF rank `2`, `alpha = 0.0` (`15,56 MB`).
  - `meepen`: PEFT Safetensors rank `8`, `alpha = 8.0` (`62,22 MB`).
- Công thức áp dụng trực tiếp trên activation FP32 trước bước A8:
  $$y = W_{4\text{A}8}(x) + s \cdot B(Ax), \quad s = \begin{cases} \text{strength} \cdot \alpha / r & \text{nếu } \alpha \neq 0 \\ \text{strength} & \text{nếu } \alpha = 0 \end{cases}$$
- Trên GPU, ma trận `B` được chuyển vị sẵn về `[rank, rows]`. Hai kernel FP32 Split-K v2 Wave64 zero-LDS (`lora_a_proj_splitk_kernel`, `lora_b_add_splitk_kernel`) chạy trên `o_proj` và `down_proj` ở cả 52 lớp; với `AtomicChat`, `embed_lookup_lora_norm` cộng delta embedding trước RMSNorm.

---

## 5. Quản lý bộ nhớ, Container `.mi50`, KV Cache và HIP Graph

### 5.1. Định dạng Container `.mi50` v1 (`src/container.hpp`, `tools/container.py`)
- Little-endian tường minh, không dump struct C++ thô:
  - Magic `"MI50CNT\0"` (8 B), `version = 1`, `layout_id = 1`, `data_align = 4096`, `tensor_align = 256`, `revision` (40 B ASCII), SHA-256 bảo vệ riêng **header (168 B)**, **thư mục (tối đa 64 MiB)** và **từng tensor** (`DtypeU8=1`, `DtypeF16=2`, `DtypeBF16=3`).
  - Target `.local/glimmer-target.mi50`: `629` mục. Assistant `.local/glimmer-assistant.mi50`: `107` mục.

### 5.2. Quy hoạch VRAM tĩnh (`WorkspacePlan` — `src/workspace.hpp`)
Toàn bộ VRAM được cấp phát một lần trước khi chạy (không `hipMalloc` trong vòng decode), cộng thêm `headroom = 256 MiB` và `ExtraVramBudget` (DMA staging, DFlash weights/taps, sparse scratch). Các bộ đệm không trùng vòng đời (Attention, FFN, Logits) dùng chung vùng `stage` trong `scratch`:

| Capacity (`chunk=512`, `vram_cache=0`) | KV Mode | Weights | KV Local (39 lớp SWA) | KV Global (13 lớp) | Tổng VRAM ước tính (`headroom 256 MiB`) | Khả dụng trên MI50 32 GiB |
|---:|---|---:|---:|---:|---:|---|
| `8.192` | `q4` | `~13,4 GiB` | `~97,5 MiB` | `~32,5 MiB` | `~14,5 GiB` | Dư `~17,5 GiB` (đủ L1 cache + DFlash) |
| `32.768` | `q4` | `~13,4 GiB` | `~97,5 MiB` | `~130 MiB` | `~14,6 GiB` | Dư `~17,3 GiB` |
| `131.072` (128K) | `q4` | `~13,4 GiB` | `~97,5 MiB` | `~520 MiB` | `~15,0 GiB` | Dư `~16,9 GiB` |
| `524.288` (512K) | `q4` | `~13,4 GiB` | `~97,5 MiB` | `~2,03 GiB` | `~16,6 GiB` | Dư `~15,3 GiB` |
| `1.048.576` (1M) | `q4` | `~13,4 GiB` | `~97,5 MiB` | `~4,06 GiB` | `~18,65 GiB` | Vừa thoải mái (vs `~27,81 GiB` ở `fp16`) |

> Kiểm tra chính xác theo cấu hình thực tế trên máy bằng: `build-native-hip/muse-run --vram-matrix --chunk 512 --kv-cache-vram-mib 4096`.

### 5.3. Prefix Reuse, Radix Session Cache & HIP Graph
- **`PrefixState` (`src/prefix.hpp`):** Định danh trạng thái bằng `PrefixKey{model_revision, tokenizer_hash, kv_layout, arithmetic, optional<AdapterKey>}`. Theo dõi `ring_watermark_` để cấm rollback vượt quá vùng giữ lại của SWA ring (`ring - 2048`), đồng thời hỗ trợ `rewind_last_chunk()` cho kịch bản coding agent chỉ sửa cuối prompt (quay về biên chunk gần nhất mà không cần snapshot).
- **`SessionCache` (`src/session_cache.hpp`):** Cây Radix theo từng `workspace_id`, chia sẻ block bất biến 512 token giữa các phiên cùng `PrefixKey` và cùng lịch chia chunk. Quản lý song song L1 HBM2 VRAM (`SlabAllocator`), L2 Pinned RAM (tối đa 2 GiB) và Pageable RAM (hỗ trợ `lz4`). Lưu đồng thời `logits` và `40 MiB` vòng đệm BF16 của assistant khi DFlash-2 bật (`PayloadResidency`).
- **`HipGraphSlot` (`src/hip_graph_slot.hpp`):** Chụp lại toàn bộ 52 lớp decode + sampler (kể cả greedy lẫn full-vocab temperature/`top_p`) vào một `hipGraphExec_t`, tự động hủy và chụp lại khi `DecodeGraphKey` thay đổi (`kv_mode`, `splits`, `fused_greedy`, `greedy`, `top_k`, `temp`, `top_p`, `lora`, `lora_sha256`, `lora_scale`). Khi decode trên GPU, `decode_step_epilogue` ghi thẳng token kế tiếp vào ô `hipHostMallocMapped` (4 byte D2H) để host quyết định dừng sau `hipStreamSynchronize`.

---

## 6. HTTP Gateway OpenAI-Compatible, JSONL IPC và Dashboard

### 6.1. Các endpoint HTTP (`tools/server.py`)

| Endpoint | Xác thực | Chức năng |
|---|---|---|
| `GET /v1/models`, `GET /v1/models/{id}` | Bearer API Key (hoặc `--allow-anonymous`) | Liệt kê / kiểm tra model phục vụ (mặc định `muse-glimmer-1.5-30b`). |
| `POST /v1/chat/completions` | Có | Tương thích OpenAI SDK, SSE streaming, `stream_options.include_usage`, `tools` & `tool_choice` (`auto`/`none`/`required`/hàm cụ thể/`allowed_tools`), `stop` (tối đa 4 chuỗi), `response_format` (`text`/`json_object`/`json_schema`), `reasoning_effort`. |
| `POST /v1/responses` | Có | OpenAI Responses API với `previous_response_id`, `store`, SSE (`response.created` → `response.in_progress` → `response.completed`/`incomplete`), `prompt_cache_key` (tự băm SHA-256 sang `pck_<32hex>` nếu dài > 128 hoặc có ký tự đặc biệt). |
| `GET/DELETE /v1/responses/{id}`, `GET .../input_items`, `POST .../cancel` | Có (cách ly theo `workspace_id`) | Quản lý lịch sử và hủy phản hồi trong phạm vi workspace (LRU công bằng theo workspace, mặc định `1024` mục). |
| `POST /v1/requests/{request_id}/cancel` | Có | Hủy riêng theo workspace và ID, dùng handle ở S>1. |
| `GET /health`, `GET /metrics` (`?format=json`) | Công khai trên bind host | Trạng thái backend, Prometheus metrics hoặc JSON thống kê. |
| `GET /`, `GET /dashboard` | Giao diện tĩnh HTML | Dashboard giám sát offline (`tools/dashboard.html`, không cần CDN/Node.js). |
| `GET /dashboard/api/state`, `GET /dashboard/api/stream` | Có (lọc theo `workspace_id`) | Ảnh chụp JSON (50 request gần nhất, chỉ metadata — không lưu nội dung prompt/output) và luồng SSE cập nhật mỗi `0,5 s` (active) / `1,0 s` (idle), giới hạn tối đa `8` luồng đồng thời. |

Khi chạy nhiều slot, `tools/dashboard.py` lọc `active_slots` theo workspace rồi lấy phần tử đầu tiên làm `active_request` để tương thích với client cũ. `waiting_requests` liệt kê các lượt chờ trong `ServeMux` của workspace. Mỗi điểm biểu đồ chứa `slot_tok_s` theo chỉ số slot vật lý từ 0 và `total_decode_tok_s` bằng tổng tốc độ các slot. Trường `decode_tok_s` vẫn phản ánh lượt hoàn tất gần nhất. Khi nhiều workspace dùng chung gateway, `tools/server.py` ẩn chuỗi thời gian chung và giao diện tính tổng từ các thẻ mà người dùng được xem.

### 6.2. Các giới hạn an toàn và đồng bộ IPC
- Kích thước body HTTP tối đa: **`16 MiB`**; độ sâu hàng đợi tối đa: **`32` request** (vượt ngưỡng trả `429`/`413` theo OpenAI error envelope `{"error": {"message", "type", "param", "code"}}`).
- Header định danh phiên: `X-Session-Id`, trường `session_id` hoặc `prompt_cache_key` (1–128 ký tự ASCII `[A-Za-z0-9_-]`).
- `tools/serve_backend.py` giao tiếp với tiến trình con `muse-run --serve` bằng JSONL một dòng/thông điệp qua `stdin`/`stdout`, kiểm tra `request_id` và tách ACK theo handle khi S>1. Chỉ S=1 sử dụng `SIGUSR1`.

---

## 7. Bảng tham số tối ưu hệ thống

### 7.1. Tham số Engine, Attention và Phép chiếu (`muse-run` & `tools/server.py`)

| Tham số | Mặc định | Giá trị hợp lệ / Ảnh hưởng | Khuyến nghị sử dụng |
|---|---|---|---|
| `--mode` | `grouped` | Chỉ `grouped` (`ADR-0001`). | Luôn giữ mặc định. |
| `--kv-mode` | `q4` | `q4` (Global Q4 + SWA FP16) hoặc `fp16` (toàn FP16). | Dùng `q4` cho mọi ngữ cảnh dài và production; chỉ dùng `fp16` để đối chứng. |
| `--capacity` | `8192` | `1 .. 1048576`. Quyết định VRAM cấp phát cho Global KV và scratch split-K. | Đặt sát nhu cầu thực tế (`32768` hoặc `131584`) để dành VRAM cho L1 session cache. |
| `--chunk` | `128` (CLI) / `512` (server) | `1 .. min(capacity, 1024)`. Lô prefill tối đa mỗi lượt forward. | Đặt **`512`** cho tốc độ prefill cao nhất (`64×64` GEMM + FA2 `TileK=64`). Sparse tối đa `512`. |
| `--adaptive-split-k` | Tắt | Bật Wave64 split-K, FA2 prefill và Invariant Octave Segments (đổi thứ tự cộng FP32). | **Nên bật** cho mọi phiên làm việc thực tế; tắt khi cần kiểm parity 100% với CPU trace. |
| `--inv-shift` | `8` | `7` (`128` segment), `8` (`256` segment) hoặc `9` (`512` segment) ở Global Q4 `pos >= 16384`. | `8` tối ưu cân bằng verify M=16 + decode (P17 giữ mặc định `8`); `9` tăng tốc decode đơn ở 128K–256K. Phải cố định giống nhau giữa target và drafter khi so greedy. |
| `--inv-compact` | Tắt | Cắt các tile Wave64 trống ở đầu mỗi octave (cần `--adaptive-split-k` + `q4`). | Bật cùng `--inv-shift 9` cho decode ngữ cảnh dài `>= 32K`. |
| `--fuse-gate-up` | Tắt | Gộp `gate_up` + SwiGLU cho prefill `M % 64 == 0` (cần `--adaptive-split-k`, không LoRA). | Bật khi cần giảm TTFT prefill trên prompt dài không dùng LoRA. |
| `--sparse-prefill` | Tắt | `adaptive` (`128/192/256` block) hoặc số nguyên top-K (`capacity <= 262144`, `chunk <= 512`). | Tùy chọn thử nghiệm tăng tốc prefill Global `>= 16K`; kết hợp `--sparse-rows {1,2,4}` và `--sparse-dense-mask <hex>` (vd `0x1ffe` để giữ dense các lớp nhạy cảm). |
| `--no-graph` | Tắt | Tắt HIP Graph capture/replay. | Chỉ dùng để gỡ lỗi hoặc đo chi phí launch; luôn để mặc định (bật Graph) khi vận hành. |
| `--warmup` | Tắt | Khởi chạy làm nóng kernel/HIP Graph ngay khi khởi động. | **Nên bật** cho `--serve` và `tools/server.py` để tránh độ trễ lạnh ở request đầu tiên. |

### 7.2. Tham số Speculative Decoding (`DFlash-2` & `PromptLookup`)

| Tham số | Mặc định | Giá trị hợp lệ / Ảnh hưởng | Khuyến nghị sử dụng |
|---|---|---|---|
| `--spec-draft-sampling` | `off` | `greedy` lấy mẫu target và so khớp, `probabilistic` dùng rejection, `auto` đo chi phí theo thuật toán và block. | Chỉ dùng cho văn bản, Top-K 2–64 và assistant đồng bộ. Launcher 256K `tools/serve.sh` mặc định dùng `--spec-draft-sampling probabilistic`, `--draft-block 4` khi dùng assistant (LoRA tắt mặc định; bật qua `--adapter`). |
| `--assistant <path>` | Tắt | Đường dẫn `.local/glimmer-assistant.mi50`. Mặc định chỉ chạy greedy. | Bật cho coding/text greedy để tăng tốc decode `~2,5–3,9×` (tốn thêm `~1,85 GiB` VRAM). |
| `--draft-block` | `adaptive` (server/serve) / `16` (CLI) / `4` (`serve.sh` probabilistic) | `adaptive`, `16`, `8`, `4`. | Dùng `adaptive` cho tải hỗn hợp (`auto`/greedy); `tools/serve.sh` tự chọn `4` cho `probabilistic` theo đo kiểm 256K. |
| `--prompt-lookup` | Tắt | Bật n-gram lookup `{32,16,8,4}` trên ngữ cảnh hiện có (không dùng cùng `--adapter`). | Hữu ích cho kịch bản sửa code lặp cấu trúc; có thể kết hợp `--assistant`. |
| `--draft-policy` | Tắt | `cost` (chọn động giữa Target / Lookup / Assistant theo `ms/token` đo thực tế). | Dùng khi chạy kết hợp `--prompt-lookup` và `--assistant` ở nhiều độ dài ngữ cảnh. |
| `--profile-draft` | Tắt | Chỉ `--serve --assistant`: ghi chi tiết `draft_fwd_ms`, `draft_head_ms`, `verify_ms`, `rollback_ms`. | Chỉ bật khi profiling (làm tách HIP Graph draft, không bật khi chạy production). |

### 7.3. Tham số KV Session Cache phân tầng & Checkpoint

| Tham số | Mặc định | Giá trị hợp lệ / Ảnh hưởng | Khuyến nghị sử dụng |
|---|---|---|---|
| `--kv-cache-vram-mib` | `0` | Ngân sách L1 HBM2 VRAM pool (MiB). | Đặt `4096`–`8192` cho gateway đa phiên (khôi phục 8K `< 0,6 ms`, 128K `~2,5 ms`). Đặt `0` nếu chỉ chạy 1 coding agent duy nhất. |
| `--kv-cache-ram-mib` | `0` (CLI) / `16384` (server) | Ngân sách L2 Host DDR4 RAM (MiB), ưu tiên pinned pool `2 GiB`. | Giữ `16384` cho đa phiên; đặt `0` (cùng `vram=0`) cho chế độ 1 coding agent giữ KV trực tiếp trên GPU. |
| `--kv-cache-max-sessions` | `32` | Số phiên đỗ tối đa trong `SessionCache`. | Điều chỉnh theo số coding agent đồng thời. |
| `--kv-cache-block-tokens` | `512` | Kích thước block Radix (`1..2048`). | Giữ bằng `--chunk` (`512`) để đạt tỷ lệ dùng chung tối đa. |
| `--kv-cache-checkpoint-tokens` | `4096` | Chu kỳ tự động lưu checkpoint khi prefill dài. | `4096` cho cân bằng tốc độ/bộ nhớ; `512` nếu thường xuyên phân nhánh ở giữa prompt. |
| `--kv-cache-min-tokens` | `512` | Ngưỡng tối thiểu để lưu snapshot phiên. | Giữ `512`. |
| `--kv-cache-compression` | `native` | `native` hoặc `lz4` (yêu cầu `liblz4`). | Giữ **`native`** (đo thực tế cho thấy LZ4 hiếm khi nén quá 5% trên KV đã lượng tử mà làm tăng thời gian lưu). |
| `--kv-cache-tail-checkpoint` | Tắt | Lưu thêm 1 checkpoint ngay trước chunk cuối (cần ngân sách cache > 0). | Bật khi workflow hay sửa phần đuôi prompt sau khi chuyển phiên; tắt nếu chỉ nối thêm liên tục. |
| `--agent-checkpoints` | Tắt | Preset cho `--serve`: ép `chunk=512`, `checkpoint_tokens=512`, và cấp tối thiểu `512 MiB` VRAM cache nếu cả 2 ngân sách đều bằng 0. | Dùng nhanh cho thử nghiệm phân nhánh dày trên coding agent. |

### 7.4. Tham số Sampling, Vision, LoRA, Logging, I/O và Gateway

| Tham số | Mặc định | Mô tả & Khuyến nghị |
|---|---|---|
| `--temp`, `--top-k`, `--top-p`, `--seed` | `1.0`, `64`, `0.95`, `906` (serve/gateway) | Khớp khuyến nghị Meta; đặt `--temp 0` (hoặc `--top-k 1`) để chạy greedy. CLI `--bench`/greedy mặc định `--temp 0`. |
| `--vision <path>`, `--vision-max-tokens`, `--vision-a8` | Tắt / `1024` / Tắt | Nạp encoder 50 lớp `glimmer-vision.mi50` (xem [docs/VISION.md](VISION.md)); `--vision-a8` bật thử nghiệm W4A8/W8A8 cho 34 lớp sau. `tools/serve.sh` bật `--vision` mặc định (`--no-vision` để tắt). |
| `--adapter <name>`, `--adapters-dir`, `--adapter-strength` | Tắt (opt-in) | Chọn `AtomicChat`, `mrfakename` hoặc `meepen` (tự tải & kiểm SHA-256 theo `docs/results/p7-adapters.json` nếu thiếu). `strength = 0` tắt hoàn toàn overhead. Không dùng chung với `--prompt-lookup` / `--draft-policy cost`. |
| `--log-file`, `--log-level`, `--trace`, `--trace-flag` | stderr / `info` / Tắt (`serve.sh`: `.local/logs/inference.jsonl`, `.local/trace.enabled`) | Ghi log JSONL quay vòng và bật trace thời gian GPU từng layer động không cần restart (xem [docs/INFERENCE_LOGGING.md](INFERENCE_LOGGING.md)). |
| `--verify-sha`, `--direct-io` | Tắt | `--verify-sha` kiểm SHA-256 mọi tensor khi nạp (`~6,76 s` ấm); `--direct-io` bật `O_DIRECT` căn 4096 B, hữu ích khi đọc lạnh từ NVMe (`~9,93 s`). |
| `--host`, `--port`, `--cors-origin` | `127.0.0.1` (`serve.sh`: `tailscale`), `8000`, tắt | Giữ bind `127.0.0.1` hoặc cấu hình khóa API khi bind Tailscale; chỉ mở `--cors-origin` cho domain cụ thể. |
| `--api-key`, `--api-keys-file`, `MUSE_API_KEYS`, `--allow-anonymous`, `--default-workspace` | Yêu cầu khóa | Định dạng `key=workspace` (hoặc JSON `{key: workspace}`). `--allow-anonymous` chỉ dùng phát triển cục bộ. |
| `--max-responses`, `--cancel-timeout`, `--lazy-start` | `1024`, `10.0 s`, tắt | `--lazy-start` trì hoãn nạp model 14,4 GB cho đến request đầu tiên. |

### 7.5. Cờ biên dịch CMake

| Cờ CMake / Macro | Mặc định | Vai trò |
|---|---|---|
| `CMAKE_BUILD_TYPE` | `Release` | Tối ưu hóa `-O3`. |
| `MUSE_HIP` | `OFF` | Bật `ON` để biên dịch toàn bộ 10 binary `gfx906` HIP. |
| `MUSE_REFERENCE` | `OFF` | Bật `ON` để build `libmuse-reference.so` (OpenMP) tăng tốc trace CPU 52 lớp. |
| `MUSE_OPENSSL`, `MUSE_LZ4` | Tự động phát hiện | Bật tự động nếu CMake tìm thấy `libcrypto` + `openssl/evp.h` (tăng tốc SHA-256 `15,6×`) và `liblz4`. |
| `-ffp-contract=off` | Bắt buộc | Giữ tính xác định FP32 trên tất cả các đơn vị tính toán. |

---

## 8. Bộ công cụ tính toán, kiểm định và đo hiệu năng

### 8.1. Các binary C++20/HIP (`build-native-hip/`)

| Binary | Vai trò tính toán / Kiểm chứng |
|---|---|
| `muse-run` | Engine suy luận 52 lớp chính (CLI, `--bench`, `--serve`, `--vram-matrix`, `--profile-decode`, `--startup-breakdown`, `--test-graph`, `--test-prefix-reuse`, `--test-dflash`, `--bench-dflash`, `--test-lora`, `--bench-lora`, `--verify-cache`, `--probe-pos`, `--probe-prefill`, `--probe-generation`, `--dump-dir`, `--audit-sparse-pos`). |
| `muse-probe` | Xác minh phần cứng MI50 (`gfx906`), kiểm tra tập lệnh `v_dot4_i32_i8` / `v_dot2_f32_f16`, đo băng thông HBM2, PCIe copy và độ trễ launch. |
| `muse-unpack` | Đo tốc độ giải mã nibble W4 với wide loads 32/64/128-bit. |
| `muse-norm`, `muse-swiglu` | Đo & kiểm bit-exact RMSNorm+A8 và SwiGLU+A8 trên GPU (đối ứng host: `muse-check-norm`, `muse-check-swiglu`). |
| `muse-gemm` | Đo & kiểm `interleaved_gemv`, `gemm_splitg_smallm`, `gemm_prefill`, gate/up fusion (`--check-interleaved`, `--bench-smallm`, `--bench-interleaved`, `--bench-gate-fusion`, `--bench-metadata`, `--bench-pipeline`). |
| `muse-attn` | Đo & kiểm QK norm, RoPE, SWA/Global attention, lịch split-K, verify, invariant octaves và block-sparse (`--bench-verify`, `--bench-schedules`, `--check-invariant`, `--check-sparse`, `--bench-sparse-select`, `--check-long-reduce`, `--bench-lds`). |
| `muse-kv-q4` | Đo & kiểm lượng tử hóa/giải mã Global Q4 KV từ ngắn đến 1M token. |
| `muse-lm-head` | Đối chiếu từng bit 202.048 logits sau repack và kiểm tra greedy 2-stage. |
| `muse-w4a16` | Đo & kiểm các kernel W4A16/BF16 của drafter DFlash-2 (`w4a16_splitg_fdot2`, `FastF16Dequant`). |

### 8.2. Công cụ Python tính toán, kiểm toán và đánh giá (`tools/`)

| Nhóm | Công cụ | Mục đích sử dụng |
|---|---|---|
| **Chuyển đổi & Kiểm toán dữ liệu** | `tools/fetch_target.py`, `tools/fetch_assistant.py`, `tools/checkpoint.py`, `tools/convert.py`, `tools/convert_assistant.py`, `tools/convert_vision.py`, `tools/audit_artifact.py`, `tools/check_meta.py`, `tools/check_tokenizer.py` | Tải shard theo SHA-256 ghim sẵn, đóng gói `.mi50` v1 nguyên tử (kể cả shard vision tùy chọn qua `tools/convert_vision.py`) và kiểm toán đảo ngược từng byte với safetensors Meta. |
| **Đối chiếu toán học & chất lượng** | `tools/reference.py`, `tools/verify_gpu_trace.py`, `tools/eval_attention_quality.py`, `tools/eval_lora_gpu.py`, `tools/score.py`, `tools/dflash_ref.py` | Sinh trace CPU 52 lớp, đối chiếu từng lớp GPU vs CPU, đo KL/cosine/PPL/top-1 holdout và needle-in-a-haystack (`8K`/`32K`/`128K`), kiểm parity LoRA và DFlash-2. |
| **Cổng kiểm định & Phần cứng** | `tools/check-isa.sh`, `tools/verify_optimization_gates.py`, `tools/mi50_telemetry.py` | Kiểm toán ISA tĩnh (`Wave64`, `0` spill, `0` dynamic stack), chạy tổ hợp cổng `host`/`isa`/`gpu-smoke`/`undervolt-sdc`, đo telemetry sysfs MI50 (`W`, `J/tok`, `tok/J`, xung DPM, nhiệt độ, bộ đếm RAS ECC fail-closed). |
| **Vision, Logging & Phân tích trace** | `tools/vision.py`, `tools/inference_log.py`, `tools/trace_summary.py` | Giải mã ảnh PNG/JPEG thành lưới 28×28 cho encoder vision, ghi log JSONL quay vòng và xếp hạng thời gian GPU từng layer theo phase/kích thước batch. |
| **Đo hiệu năng & Profiling** | `tools/profile-layers.sh`, `tools/profile_layers.py`, `tools/bench_load.py`, `tools/bench_longctx.py`, `tools/bench_sessions.py`, `tools/bench_agent.py`, `tools/bench_prefill_ab.py`, `tools/bench_baselines.py`, `tools/probe_speculation.py`, `tools/bench_vision.py` | Profiling `rocprofv3` từng lớp, phân rã thời gian nạp model (`open`/`read`/`sha256`/`h2d`/`repack`), đo A/B luân phiên ABBA trên ngữ cảnh dài, benchmark KV cache đa phiên, coding agent và speculative decoding, đối chiếu FP32/A8 của encoder vision trên ảnh local (`tools/bench_vision.py`). |
