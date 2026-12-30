# Lộ trình Tối ưu Phần cứng AMD Instinct MI50 (`P8`–`P19`)

## P19 · Sửa cuối prompt

[Kế hoạch](MI50_P19_OPTIMIZATION_PLAN.md) · [Checklist](tickets/P19-agent.md) · [Kết quả](results/mi50-p19.md). Đo chi phí lưu thêm một checkpoint trước chunk cuối cho coding agent.

## P18 · Độ trễ coding agent

[Kế hoạch](MI50_P18_OPTIMIZATION_PLAN.md) · [Checklist](tickets/P18-agent.md) · [Số đo MI50](results/mi50-p18.md). Hoàn thành 8/8 thử nghiệm. Khi bật DFlash và cache, TTFT 4K giảm 3,38%. Tổng thời gian hai yêu cầu giảm 2,63%, dưới mục tiêu 5%. Giữ mặc định.

## P17 · Tối ưu prefill và decode context dài

[Kế hoạch và KPI](MI50_P17_OPTIMIZATION_PLAN.md) · [Checklist](tickets/P17-long-context.md) · [Nghiệm thu](results/mi50-p17.md#nghiệm-thu-p17-07). Giữ shift 8 trên adaptive, fusion Gate/Up tùy chọn và DFlash tắt mặc định. Với DFlash đã bật trong `--serve` và không lưu checkpoint, chỉ cập nhật các chunk có thể đi vào cửa sổ assistant 2.048 token. Chưa phát hành Turbo vì độ trễ token đầu tăng trên tác vụ ngắn.

## P16 · Global Q4 và prefill ở context dài

[Tiến độ](tickets/P16-long-context.md) · [Kết quả](results/mi50-p16.md). Tái sử dụng metadata khi giải mã Q4, đo riêng chi phí chia đoạn và reduction, kiểm tra GEMM interleave trên đúng đường chạy của engine.

## Trụ cột P15 · Ngữ cảnh dài: lịch segment bất biến và verify FA2 (T1–T2)

[Kế hoạch](MI50_LONG_CONTEXT_PLAN.md) · [Kết quả MI50](results/mi50-p15.md). Global Q4 decode và verify dùng segment cố định theo octave, nên M=1 và M=16 cho partial giống từng bit và verify dùng được kernel FA2.

## Trụ cột P14 · Một coding agent trên MI50 (T1–T2)

[Kế hoạch và tiêu chí](MI50_SINGLE_AGENT_OPTIMIZATION_PLAN.md) · [Tám ticket](tickets/P14-single-agent-optimization.md). Ưu tiên prompt lookup và tái sử dụng KV. Các lượt đo nhanh hiện tập trung ở 128K và 256K. [Kết quả P14](results/mi50-p14.md) phân biệt probe KV tổng hợp với phép đo nạp đủ prompt.

**Cập nhật `c722bf8`.** FA2 verify của P10-06 đã bị loại khỏi đường xác minh draft sau khi sinh sai token greedy ở 256K. Engine giữ FA2 cho prefill và dùng lịch decode M=1 cho mọi nguồn draft. Các số liệu FA2 verify dưới đây chỉ mô tả bản thử lịch sử.

Tài liệu đặc tả kỹ thuật cho giai đoạn tối ưu tiếp theo trên cùng phần cứng **AMD Instinct MI50 32 GiB (`gfx906:sramecc+:xnack-`)**, nối tiếp sau Đợt 7 (commit `4554d40`) và giữ nguyên [ADR-0001](adr/ADR-0001-grouped-only-architecture.md). Từng hạng mục được quản lý qua checklist tại [docs/tickets/README.md](tickets/README.md) và đo đối chứng A/B theo [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).

![Hình: Kiến trúc bộ nhớ 32 GiB HBM2 và 6 trụ cột tối ưu P8–P13](diagrams/H01-mi50-execution-and-memory-hierarchy.drawio)

---

## Cập nhật ngày 27/12/2026 · Ưu tiên theo trace 52 layer & phản biện kế hoạch

[Từng bước đo](MI50_LAYER_TRACE.md) · [Dữ liệu và phản biện](results/mi50-layers.md) · [Checklist P9](tickets/P9-long-context-attention.md#p9-05)

Bảng ở mục 2 mô tả mốc lịch sử `4554d40`. Bảng tổng kết P8–P13 dùng mốc **`537b52a`** (đã đóng: `P9-03` FA2 prefill, `P9-04` kiểm định adaptive, `P10-01..07` toàn bộ DFlash-2 v2 + `--serve` + quick-wins, `P11-01..03` L1 HBM2 Session Pool + coalesced PCIe DMA, `P12-01` GEMM prefill XOR-swizzle, `P12-04` startup I/O, `P13-01` telemetry; cùng `P8-02` repack `lm_head` v1, `P8-03` gộp `attention_reduce_a8` 4-split, `P8-04` Split-K v2 LoRA, `P9-01` SWA 2-head FP32, `P9-02` dời mốc 256 split lên `131.072`, và `P9-05` trace 52 layer). Từ 32K đến 128K, Global Attention giải thích hơn 99% phần thời gian GPU tăng thêm của cả hai pha trên KV trung tính.

| Ưu tiên | Hạng mục | Bằng chứng | Hành động kế tiếp |
|---|---|---|---|
| **ĐÃ ĐÓNG (Gate)** | **`P9-04` · Kiểm định adaptive** | **`established`**: [dist](results/p9-04-dist-mi50.json) `mean_kl=0,000333`, `ppl_delta=-0,000066%`, `top1/top5=100%` (`192/192`); [needle](results/p9-04-needle-mi50.json) **`9/9` (`100%`)** ở `8K/32K/128K` | Giữ mặc định lịch cố định cho trace bit-exact; khuyến nghị `--adaptive-split-k` cho `--serve` ngữ cảnh dài. |
| **ĐÃ ĐÓNG (T1)** | **`P13-01` · Telemetry MI50** | [pp512](results/p13-01-pp512-mi50.json) (`97,37 W` tb gồm load, max `201 W`, `SCLK p50=1531 MHz`), [decode 8K](results/p13-01-decode8k-mi50.json) (`102,58 W`, max `209 W`, `SCLK p50=1588,5 MHz`), `ecc_ok=true` | Tiếp tục `P13-02` (`FCLK 1278 MHz` A/B) khi cần. |
| **ĐÃ ĐÓNG (T1)** | **`P12-04` · Startup I/O & SHA-256** | [p12-04-load-mi50.json](results/p12-04-load-mi50.json): `warm_sha` **`84,96 -> 6,76 s` (12,6×)**; `warm_no_sha` **`3,64 -> 2,72 s`** (`open_ms: 0,02 ms`, `read_ms: 1,25 s @ 11,52 GB/s`); `cold_direct_io` **`9,93 s` (`1,65 GB/s` = 92% trần NVMe `1,80 GB/s`)** | Giữ `ADR-0003` v2 `Đề xuất` (tạm hoãn do `repack_ms` chỉ `~82 ms`). |
| **TIẾN ĐỘ (T1)** | **`P8-04` · Split-K FP32 LoRA** | Re-baseline `meepen=34,91 tok/s (+26,35%, +5,974 ms)`; Split-K v2 Wave64 zero-LDS đạt **`41,57 tok/s (+6,13%, +1,390 ms)`** — giảm **4,30×** overhead, parity pass | Cần fusion `lora_b_add` vào norm/residual nếu muốn giảm xuống gần sàn `208 × 1,46 µs ≈ 0,30 ms` (`< 2%`). |
| **ĐÃ ĐÓNG (T1)** | **`P12-01` · GEMM prefill XOR-swizzle (`16 KiB`, `0` conflict)** | [p12-01-gemm-prefill-mi50.json](results/p12-01-gemm-prefill-mi50.json): bác bỏ `64x32_2x2` (`16,8 TOPS`) và `62 VGPR / 16w/CU` (`841 ms`); triển khai `lt4_a0w1_pv` (`84 VGPR, 16 KiB LDS, 12w/CU, 0 spill`, `LDSBankConflict=0,00`, `VALUBusy=85,63%`). A/B `512/256/128/513`: **`+10,36–12,19%`**; `gemm_prefill` `32K` **`837,16 → 753,93 ms`** (`-9,94%`), tổng GPU `1.270,66 ms` (**`1,366×` nhanh hơn `llama.cpp`**). Full prefill `8K`: **`519,81 tok/s`**, `32K`: **`446,71 tok/s`**. | Tiếp tục hoàn tất `P10-01` / `P10-02`. |
| **ĐÃ ĐÓNG (T2)** | **`P10-01` · Batch verify attention + Split-K small-M + fused argmax** | [p10-01-dflash-after-mi50.json](results/p10-01-dflash-after-mi50.json): `wave_attention_verify` (`2195 → 633` kernel, `-71,2%` launch tại `pos>=2048`), `gemm_splitg_smallm` (`M=8`: `54,42 → 32,35 ms`, `-40,6%`; `M=16`: `67,61 → 47,18 ms`, `-30,2%`, `memcmp==0`, zero spill), và `VerifyArgmaxStore` (bỏ ghi `12,9 MiB` logits VRAM). Riêng `P10-01` giảm `verify -20,7%..-32,7%`; kết hợp `P10-06` đạt **`-37,3%..-46,1%`** ở `16K` và **`-57,4%` (`2,35×`)** ở `128K M=16`. Toàn bộ `greedy_exact_match=true`. | Đã đóng (kết hợp `P10-06`). |
| **ĐÃ ĐÓNG (T2)** | **`P10-02` · Repack W4A16, gộp QKV, BF16 `fdot2` & GQA-4 split-K drafter** | [p10-02-dflash-after-mi50.json](results/p10-02-dflash-after-mi50.json): repack tại chỗ `weight_group<128>` (`16 MiB` temp) + ghép `qkv [6144, 6656]` + `w4a16_splitg_fdot2` (`9,5–12,5 KiB` LDS / `16w/CU`, exact FP32-BF16 `rel_l2 = 8,6e-7..1,12e-6`, zero spill) + `bf16_direct_fdot2` + `dflash_attn_gqa4_fdot2_kernel<1\|8\|16>`. Trace parity Meta thật (`block16` `9,87e-3`, `block8` `8,99e-3`, exact drafts); `draft_fwd + draft_head` giảm **`2,10×`** (`dflash_16`), kết hợp `P10-07` (`FastF16Dequant=true`) đạt **`2,49×`** (`1192,6 → 478,14 ms` trên `fixed vi dflash_16`). Toàn bộ `greedy_exact_match=true`. | Đã đóng (kết hợp `P10-07`). |
| **ĐÃ ĐÓNG (T2)** | **`P10-03` · GPU draft-verify handoff & HIP Graph cho drafter** | [p10-03-dflash-after-mi50.json](results/p10-03-dflash-after-mi50.json): `PinnedBuffer`, `dflash_prepare_draft_ids_kernel`, `dflash_pack_verify_ids_kernel`, `d_pos_base`/`d_ctx_len`/`d_anchor_ptr`, HIP Graph `graphs_[3][3]` theo `(block_size ∈ {4,8,16}, splits ∈ {1,8,16})` và 1 `hipStreamSynchronize`/chu kỳ. `--test-dflash` fixed/adaptive PASS (`drafter_graph_captures=8`, `replays=50`, `ring_wrap_2048_exact=true`, `forced_cases_exact=true`), giảm `~0,1–0,2 ms/chu kỳ`, toàn bộ `greedy_exact_match=true`. | Đã đóng. |
| **ĐÃ ĐÓNG (T2)** | **`P10-04` · `AdaptiveDraftPolicy` EMA & `gemm_splitg_smallm<4>`** | [p10-04-dflash-after-mi50.json](results/p10-04-dflash-after-mi50.json): `gemm_splitg_smallm<4, 32, 1, 2, 4>` (`block4` **`64,62 → 88,40 tok/s`**, `+37%`) + `AdaptiveDraftPolicy` (`alpha=0,35, ema=0,45, 16→8 < 0,20`, bypass `8` bước gộp commit). `dflash_adaptive`: **Fixed** `py` **`89,85` (`2,04×`)**, `vi` **`50,73` (`1,16×`)**, `en` **`51,06` (`1,16×`)**; **Adaptive** `py` **`89,67` (`2,04×`)**, `vi` **`47,98` (`1,09×`)**, `en` **`56,06` (`1,27×`)**; toàn bộ `greedy_exact_match=true`. | Đã đóng. |
| **ĐÃ ĐÓNG (T2)** | **`P10-05` · DFlash-2 trong `--serve` & HTTP gateway** | [p10-05-serve-dflash-mi50.json](results/p10-05-serve-dflash-mi50.json): tích hợp `--assistant` & `--draft-block adaptive` vào `--serve` và `tools/server.py`, snapshot `40 MiB` SWA-2048 BF16 ring vào `SessionCache`/`KvTransfer` (cô lập LoRA & non-greedy, `all_greedy_exact_match=true`, `stream_exact=true`). `B1/B2`: **`123,61–124,06 tok/s` (`2,89×`)**; `bench_agent --max-tokens 64`: `s=1` `43,21 → 74,93 tok/s` (`1,73×`, `-27,0%` elapsed), `s=4` `43,14 → 64,80 p50 / 74,68 p95` (`-25,6%` elapsed). | Triển khai `P10-06` & bỏ DFlash cho `max_tokens <= 4`. |
| **ĐÃ ĐÓNG (T2)** | **`P10-06` · Small-M `1bar_pf` + thử nghiệm FA2 verify đã gỡ** | [p10-06-verify-gemm16-fa2v-mi50.json](results/p10-06-verify-gemm16-fa2v-mi50.json): `gemm_splitg_smallm` `OneBarrier` (`M=4` toàn bộ `1bar_pf`; `M=16` `gate_up` `2bar_pf` `-3,27 ms/52L`, `qkvg`/`o`/`down` `1bar_pf`, `memcmp == 0`); bản thử từng dùng `fa2_t4_k32` (`63 VGPR`, `16w/CU`) cho Global Q4 verify `pos >= 8K, M >= 4` (`128K M=16`: `9,72 → 4,14 ms/L`, **`2,35×`**). `16K` thực tế: **`159,46 tok/s` (`3,96×` standalone `40,22`)**, `verify/cyc` `123,16 → 77,03 ms` (`-37,5%`), `eq=true`; `mean_kl=0,001176`, `top1/top5=1,0`. | Đã hoàn tất `P10-07`. |
| **ĐÃ ĐÓNG (T2)** | **`P10-07` · DFlash-2 quick-wins (short-tail, Wave64 topk/selector, `FastF16Dequant`)** | [p10-07-dflash-quickwins-mi50.json](results/p10-07-dflash-quickwins-mi50.json): short-tail guard (`rem_out <= 2` 1-token w/ tap + commit; `turn1_tok2`: `11,98 → 42,64 tok/s`, `bench_agent tok2`: `42,58–42,78 tok/s`); `dflash_topk_stage1_kernel` Wave64 shuffle-reduce + split `dflash_topk_stage2_merge_kernel` / `dflash_selector_walk_kernel` (`draft_selector_ms` giảm ~`2×`: `1,23 → 0,62–0,66 ms/cyc`); `FastF16Dequant=true` (`0x64006400`) trên 5 call nóng non-trace (`M=4`: `63 → 57 VGPR`, `M=8`: `57`, `M=16`: `64`, zero spill): **`18/18` thắng**, `draft_fwd -14,53%`, `draft_head -16,25%`, tổng `tok/s +4,21%`, `max_acc_drop=0,0000`, `all eq=true`. `py` adaptive: `dflash_16` **`148,54 tok/s` (`3,37×`)**, `dflash_adaptive` **`131,66 tok/s` (`2,99×`)**. `bench_agent --vram-mib 4096 --max-tokens 64`: `s=1` **`81,03 tok/s` (`+8,1%` vs `P10-05`)**, `s=4` **`70,10 p50 / 80,82 p95`**, `restore_ms=0,172–0,175 ms`. | Đo `128K+` end-to-end với `--assistant` + `--kv-cache-vram-mib`; hoặc kiểm định lại `fa2_t4_k32` `sp=64` cho token sát ngưỡng ở `16K`. |
| **ĐÃ ĐÓNG (T3/T2)** | **`P11-01..03` · L1 HBM2 Session Pool & Coalesced PCIe DMA** | [p11-02-03-vram-cache-mi50.json](results/p11-02-03-vram-cache-mi50.json): `ADR-0002` `Đã chấp nhận`, `WorkspacePlan` hỗ trợ `--kv-cache-vram-mib`/`--batch-slots`; `kv_scatter_gather_planes_kernel` xoay bank HBM2 (**`726,75 GB/s` / `0,319 ms` 8K**), pinned L2 pool `2 GiB` + DDIO `2 MiB` fallback, L1 `logits`/assistant D2D, LRU demote L1→L2. **8K L2 RAM `30,16 → 9,86 ms` (`11,75 GB/s`, `3,06×`)**; **8K L1 VRAM `0,495–0,572 ms` (`ttft 1,04 ms`)**; **128K L1 `2,483 ms` vs L2 `53,890 ms` (`21,7×`)**; toàn bộ `cache_exact=true`. | Hoãn `P11-04/05` batched decode cho single-user `B=1`; chuyển sang DFlash-2 quick-wins. |
| **ĐÃ ĐÓNG (T1, opt-in)** | **`P9-03` · FA2 Prefill (`--adaptive-split-k`)** | [p9-06-fa2-prefill-mi50.json](results/p9-06-fa2-prefill-mi50.json): `t4_k64`/`t4_k32` (`Block=512`, `16w/CU`, `62–63 VGPR`, zero spill, `v_exp_f32` + DPP `dpp_sum_8`). `rocprofv3` `pos=32256, chunk=512`: Global ×13 **`975,06 → 356,34 ms`** (`2,74×`, `VALUBusy=81,76%`), SWA ×39 **`224,92 → 95,14 ms`** (`2,36×`, `LDSBankConflict=0,00`), tổng GPU **`2.130,14 → 1.357,07 ms`** (**`1,28×` nhanh hơn `llama.cpp` `1.735,42 ms`**). Full prefill `8K`: **`479,00 tok/s`** (`1,175×`); `32K`: **`413,89 tok/s`** (`1,346×`); `128K`: **`278,39 tok/s`** (`1,73×`). Quality: `mean_kl=0,000898`, `ppl_delta=-0,365%`, `top1/top5=100%`, needle `8K/32K` `6/6`, `128K` `1/1`. | Đã kết hợp với `P12-01` đạt `8K=519,81` / `32K=446,71 tok/s`. |
| **#1 (T1, lịch cố định)** | **`P9-06` · Global prefill cố định** | Lịch cố định FP32 giữ nguyên (`975,06 ms`/chunk 512) cho đối chiếu bit-exact `ADR-0001`; nhu cầu thực tế ở ngữ cảnh dài đã được FA2 opt-in (`P9-03`) giải quyết (`356,34 ms`). | Chỉ mở lại nếu cần tăng tốc cả nhánh mặc định bit-exact. |
| **#2 (T1)** | **`P9-07` · SWA decode cố định** | 32 block trên 60 CU, `49.664 B` LDS/block, VALU 19,8% tại 32K (`4,75 ms`/39 layer) | Tăng việc độc lập khi tính điểm, tính cả chi phí ghi tạm và ghép kết quả. |
| **#3 (T1)** | **`P9-08` · Global decode cố định** | 128K đọc ~`42,2 MB`/layer so với `41,94 MB` KV hữu ích (`37,16 ms`/13 layer) | Đo tile V và barrier trước khi đầu tư giảm lưu lượng HBM. |

### Phản biện kế hoạch đã ghi nhận (27/12/2026)

1. **`P9-04` (`eval_attention_quality.py`)**: Bộ holdout cũ chỉ dài `96` token (`prefix_len=32`), chưa kích hoạt `WaveHalf<2>` (`pos >= 1024`) hay `WaveQ4<2>` (`pos >= 4096`), và có lỗi lệch 1 bước khi tính `ppl_delta_pct`. Đã sửa sang văn bản thực `prefix_len=4200`, filler tự nhiên + so khớp văn bản decode + sanity check lịch cố định.
2. **`P12-04` vs `ADR-0003` v2 & `O_DIRECT`**: Trên `/mnt/skhynix`, trần đọc NVMe thực tế (`dd iflag=direct`) là **`1,80 GB/s`** (`~8,8 s` sàn cold cho `14,36 GB`), sàn PCIe Gen3 H2D + HIP init warm là **`~2,0 s`**, còn `repack_ms` chỉ `81–82 ms`. Mục tiêu cũ `<= 5,2 s` cold / `<= 1,5 s` warm vượt trần vật lý; `P12-04` đã hoàn tất tối ưu I/O/SHA-256 trên `v1` (căn `4096 B` cho tensor `256 B`-aligned tránh `EINVAL`).
3. **`P9-06` sàn VALU lịch cố định**: Thứ tự cố định (`16 v_mul + 15 v_add` + `expf` và rescale mỗi khóa) có sàn VALU `~650–750 ms`/chunk 512 ở 32K. Muốn tiệm cận `llama.cpp` (`312 ms`) cần nhánh FlashAttention-2 dưới `--adaptive-split-k` (nay đã mở khóa nhờ `P9-04`).
4. **`P8-04` không cần BF16/FP16 `fdot2`**: Tổng trọng số rank-8 `meepen` chỉ `59,3 MiB` (`~0,10 ms`). Pure FP32 Split-K v2 đã giảm overhead **4,30×** (`+5,974 -> +1,390 ms`); phần dư còn lại bị chi phối bởi `208` launch/token (`~0,30 ms` sàn empty launch) và đọc-ghi `d_o_out`/`d_down`.
5. **`P10-01` baseline Q4 mới**: Đã chụp [p10-01-dflash-baseline-mi50.json](results/p10-01-dflash-baseline-mi50.json) — fixed `py=64,69 tok/s` (`1,48×`), adaptive `py=62,99 tok/s` (`1,43×`), toàn bộ `greedy_exact_match=true`.

### Giả thuyết đã bác bỏ trên MI50 (không lặp lại)

| Hạng mục | Giả thuyết ban đầu | Kết quả thực đo | Nguồn |
|---|---|---|---|
| `P8-01` | `o_proj` 2-wave + gộp LDS | Chậm hơn (`26,69 -> 33,69 µs`; chẵn/lẻ `614` vs `674 GB/s`) | [p8-mi50.md](results/p8-mi50.md) |
| `P8-03` | `swiglu_a8_1pass` 1 block 1024 luồng | Chậm 5,4× (`6,46 -> 35,09 µs`, tụt 78 → 1 CU) | [P8_REVIEW.md](P8_REVIEW.md) |
| `P8-03` | `post_norm` 256 luồng giữ `reg[26]` | Chậm hơn (`10,95 -> 12,92 µs`) | [P8_REVIEW.md](P8_REVIEW.md) |
| `P8-03` | Gối đầu 2 `hipGraphLaunch` | Không an toàn khi dừng EOS / quay vòng SWA / RNG | [P8_REVIEW.md](P8_REVIEW.md) |
| `P9-01` | `fdot2` thẳng & bù hi/lo; 4-head | Thẳng lệch `27×`; bù `18,14` vs `18,00 µs` (80 VGPR); 4-head 110 VGPR | [p9-01-mi50.md](results/p9-01-mi50.md) |
| `P9-02` | `gqa_tile_attention_q4<8,16>` `fdot2`/`sdot4` | Lệch `38×–540×` ngưỡng `1e-5`; `1M` vẫn mất `51,2 ms` (> ngân sách `40 ms`) | [p9-02-mi50.md](results/p9-02-mi50.md) |
| `P9-03` | `TileQ=4/8` SWA prefill | Chậm hơn `TileQ=2` trên 39 lớp SWA do barrier và giảm số block | [p9-03-mi50.md](results/p9-03-mi50.md) |

Gate/up decode đạt khoảng `725 GB/s` ở 32K. Riêng 5 nhóm GEMV decode (`qkvg + out + gate_up + down + lm_head`) đã tốn `19,662 ms` (trần HBM2 đọc `13,97 GB / 770,5 GB/s = 18,13 ms`), nên mục tiêu cũ `49,5 tok/s` (`20,20 ms/tok`) vượt trần vật lý. Ưu tiên attention, `P9-04`, `P10`, `P11` và chẩn đoán startup `P12-04`. Giữ `--adaptive-split-k` là opt-in đến khi qua cổng `P9-04`. Không dùng kết quả probe thay cho nạp đủ context.

## 1. Hồ sơ Phần cứng Thực tế & Trần Roofline của Hệ thống MI50

Số liệu đo trực tiếp trên máy chủ (`rocminfo`, `sysfs`, [p0-probe-mi50.txt](results/p0-probe-mi50.txt), [mi50-hardware-utilization.json](results/mi50-hardware-utilization.json)):

| Thông số phần cứng | Giá trị thực đo / phần cứng | Ý nghĩa trực tiếp đối với kernel `gfx906` |
|---|---|---|
| GPU & Kiến trúc | MI50 32 GiB (`0x66a0`), 60 CU / 240 SIMD, Wave64 | Cần `>= 60` đến `>= 240` workgroup để bão hòa chip; 1 WG chỉ chạy trên 1 CU |
| Thanh ghi & LDS | `64 KiB` LDS/CU; `256` VGPR/luồng (cấp theo bội 4) | `<= 64 VGPR`: 16 wave/CU; `65..84`: 12 wave/CU (-25%); `85..128`: 8 wave/CU (-50%) |
| Băng thông HBM2 | Lý thuyết `1.024 GB/s`; probe đọc tuần tự **`770,5 GB/s`**; copy D2D `762–795 GB/s` | Trần tuyệt đối cho mọi kernel memory-bound (`M <= 8`) |
| Dung lượng HBM2 | `32.732 MiB` khả dụng; `32K GlobalQ4` chỉ dùng `~14,6 GiB` | Còn trống **`~17,5 GiB` HBM2** (>15,5 GiB kể cả khi nạp thêm DFlash-2 + LoRA) |
| Lệnh tăng tốc dot | `v_dot4_i32_i8`: **`50,00 TOPS`** (`5,42 µs` probe); `v_dot2_f32_f16`: `4,90 µs` (~25+ TFLOPS); `v_dot8_u32_u4` khả dụng ISA | `v_dot2_f32_f16` và `v_dot8_u32_u4` **chưa được sử dụng** trong engine suy luận |
| Điểm gãy Roofline | `0,515625 B/weight` (`3,88 ops/B` ở `M=1`) | Cân bằng tại $M^* \approx 10\text{--}16$ token (`M <= 8`: memory-bound; `M >= 32`: compute/VALU-bound) |
| Trần công suất VBIOS | Khóa cứng `178,0 W` (`113-D1640200-043`); `junction = 52–69 °C` | `SCLK` bị ép giảm từ `1800 MHz` xuống `1568–1628 MHz` (decode) và **`1487,8 MHz`** (`pp512`); `FCLK` mới ở DPM6 (`1080` vs max `1278 MHz`); `pp_od_clk_voltage` đã xuất hiện trong sysfs (cần kiểm quyền ghi/ổn định dưới `178 W`) |
| Host & Liên kết | Xeon E5-2686 v4 (18C/36T), `62 GiB` DDR4, PCIe Gen3 x16 (`8.0 GT/s`, `~12,4 GB/s`) | PCIe là điểm nghẽn chuyển snapshot KV nếu phân mảnh DMA nhỏ hoặc thiếu L1 VRAM pool |

---

## 2. Phân rã Thời gian & Chẩn đoán 7 Điểm nghẽn Vi kiến trúc (Mốc `4554d40`)

Tổng hợp từ [mi50-round3-hardware.json](results/mi50-round3-hardware.json), [p5-dflash-bench-mi50.json](results/p5-dflash-bench-mi50.json), [p7-lora-eval-mi50.json](results/p7-lora-eval-mi50.json) và [SESSION_CACHE.md](SESSION_CACHE.md):

| Chế độ đo | Hiệu năng hiện tại | Tỷ lệ HBM2 / Compute | Điểm nghẽn thực sự trong mã nguồn |
|---|---:|---:|---|
| Decode `M=1` ngắn | `43,5–43,7 tok/s` (`22,99 ms`) | `598,4 GB/s` (77,7%) / `2,31 TOPS` (4,6%) | `o_proj` `494 GB/s`, `lm_head` `604 GB/s` (`VALUUtil=79,35%`), `2,07 ms` kernel 1-CU & trung gian HBM |
| Decode `M=1` tại `64K` | `35,1–35,4 tok/s` (`28,50 ms`) | `497,6 GB/s` (64,6%) / `VALUBusy=31,9%` | `wave_attention<KvQ4Group, 2>` tốn `4,33 ms` với `VALUBusy=73,1%` do giải mã Q4 lặp 8 lần |
| Decode `M=1` tại `1M` | `12,18 tok/s` (`~82,1 ms`) | `~180 GB/s` (~23%) | Giải mã Q4 lặp + giảm 512 phần split-K |
| Prefill `M=512` | `523,39 tok/s` (`978 ms`) | `30,36 TOPS` GEMM (60,7%) | `gemm_prefill<64,64>` dùng `82 VGPR` (chỉ 12/16 wave/CU) + `SCLK` tụt còn `1488 MHz` dưới 178 W |
| Prefill dài `8K` | `384,4 tok/s` (-26,5%) | Tắc L2/LDS attention | [prefill_attention.hpp](../src/prefill_attention.hpp) dùng `TileQ = 1` (`blockIdx.y = tok`), nạp/giải mã lại toàn bộ KV từng token |
| DFlash-2 (`--assistant`) | `56,5 tok/s` (Py), `19,9–28,0` (VI/EN) | Drafter `< 13%` HBM2 | Drafter W4A16 chưa repack, 0 HIP Graph; `verify` bắn `count=1` (16 launch/lớp); chưa nối `--serve` |
| Đa phiên (`32 sessions`) | Tuần tự `B=1` (`~40 tok/s` tổng) | Restore `3,84 GB/s` (33% PCIe) | Thiếu L1 VRAM Cache trên `17,5 GiB` trống; `KvTransfer` bắn 728 DMA nhỏ; `queue p50 = 14,1 s` |

### Chi tiết 7 điểm nghẽn đã định vị trong mã nguồn

1. **Lệch coalescing trong `o_proj` ([src/dispatch_gemm.hpp](../src/dispatch_gemm.hpp#L130-L152))**: `interleaved_gemv<16, M>` đặt `step = 2, block = 64` và `part = (threadIdx.x / 8) % 2`. Trong cùng một Wave64, các cụm 8 lane chẵn và lẻ đọc hai nhóm `g` và `g + 1` cách nhau `128 × 128 B = 16 KiB` trong bộ nhớ repacked, xé đôi giao dịch bộ nhớ của wave và tụt băng thông xuống `494 GB/s` (so với `722,5 GB/s` của `gate_up`).
2. **`lm_head` chưa repack & phân kỳ nhánh ([src/lm_head_kernels.hpp](../src/lm_head_kernels.hpp#L118-L162))**: Do `202.048 = 1578 × 128 + 64` lẻ 64 hàng, `repack_projection` bỏ qua `lm_head`. Kernel `tiled_lm_head_greedy_stage1` đọc nhảy cóc `3.328 B`, giảm bằng `__shfl_down` qua LDS `ds_bpermute` và tải `Params` trong `if (!lane && valid)`, kéo `VALUUtilization` xuống `79,35%`.
3. **`2,07 ms/tok` ở các kernel phụ trợ 1-CU và trung gian HBM ([norm](../src/norm_a8.hpp), [SwiGLU](../src/swiglu_a8.hpp), [attention](../src/attention_kernels.hpp))**: `batched_post_norm_res_pre_norm_a8` chạy `dim3(1)` (1/60 CU, `26,6 KiB` LDS `s[6656]`, 7 `__syncthreads()`, `1,34 ms/tok`); `batched_swiglu_stage1/stage2` ghi rồi đọc lại `4,05 MB` `d_swiglu` ở VRAM (`0,35 ms/tok`); `attention_a8` đọc lại `d_attn_out` ngay sau `attention_splitk_reduce` với `L2CacheHit = 4,15%` (`0,20 ms/tok`).
4. **Giải mã lặp `8×–16×` trong attention & bỏ quên `v_dot2_f32_f16` ([src/wave_attention.hpp](../src/wave_attention.hpp))**: Global Q4 mới dùng `Heads = 2` trên 16 Q head/KV head nên mỗi nhóm `KvQ4Group` bị giải mã lặp 8 lần bằng ~64 lệnh FP32 (`VALUBusy = 73,1%` tại `64K`). Local SWA FP16 khóa `Heads = 1` và dùng `half22float2` + `fmaf` thay vì `__builtin_amdgcn_fdot2`.
5. **Phân mảnh `DFlash-2` verify & drafter chưa repack ([src/engine.hpp](../src/engine.hpp#L628), [src/w4a16_kernels.hpp](../src/w4a16_kernels.hpp), [src/dflash.hpp](../src/dflash.hpp))**: Khi bật `--adaptive-split-k`, `if (verify && adaptive_split_k_ && splits > 1) count = 1;` tạo `16` launch tuần tự/lớp (`1.664` launch phụ); drafter W4A16 đọc row-major chưa repack, `q/k/v` tách rời (`k/v` chỉ dùng 16/60 CU), `dflash_attn_bf16_kernel` thiếu split-K/GQA và không vào được `--serve`.
6. **GPU LoRA chạy trên `1/60 CU` ([src/lora_kernels.hpp](../src/lora_kernels.hpp#L92-L120))**: `lora_a_proj_kernel` chạy `Grid = dim3(m)` nên tại `M=1` chỉ 1 CU đọc toàn bộ `59,3 MiB` `meepen` FP32 qua 104 launch/token (`-14,5%` tốc độ).
7. **DMA PCIe phân mảnh & Startup Repack ([src/kv_transfer.hpp](../src/kv_transfer.hpp), [src/engine.hpp](../src/engine.hpp#L470-L483))**: `KvTransfer` đồng bộ `hipStreamSynchronize` theo từng block 512 token với 78/26 lệnh DMA nhỏ (`3,84 GB/s`); startup mở `std::ifstream` 629 lần và thực hiện `~40 GiB` HBM D2D repack trên GPU.

---

## 3. Đặc tả Kỹ thuật 6 Trụ cột Tối ưu (`P8`–`P13`)

### Trụ cột `P8`: Tối ưu `M=1` Decode sát trần HBM2 & GPU LoRA đa-CU (Tier T1)

- **Tệp mục tiêu**: [dispatch_gemm.hpp](../src/dispatch_gemm.hpp), [lm_head_kernels.hpp](../src/lm_head_kernels.hpp), [norm_a8.hpp](../src/norm_a8.hpp), [swiglu_a8.hpp](../src/swiglu_a8.hpp), [attention_kernels.hpp](../src/attention_kernels.hpp), [lora.hpp](../src/lora.hpp), [lora_kernels.hpp](../src/lora_kernels.hpp), [engine.hpp](../src/engine.hpp).
- **Quy tắc số học**: `lm_head` repacked và `post_norm<StrictOrder=true>` giữ nguyên thứ tự cộng FP32 để khớp từng bit với trace chuẩn. Bất kỳ thay đổi thứ tự nhóm hoặc giảm độ chính xác (nếu thử nghiệm sau FP32) đều giữ opt-in dưới `--adaptive-split-k` và phải qua kiểm định KL/PPL/top-1.
- **Trạng thái & Kỹ thuật chính**:
  1. **`P8-01` `o_proj` (mở, tìm phương án zero-LDS)**: Giả thuyết 2-wave gộp LDS đã bị bác bỏ (`26,69 -> 33,69 µs`). Chỉ mở lại nếu tìm được cách đọc liền khối không chuyển từng phần tử qua LDS và thắng A/B cùng phiên trên `M=1..4`.
  2. **`P8-02` `lm_head` repacked + gộp song song (đã xong phần `v1`)**: Đệm `202.112` hàng và repack trong VRAM đạt `99,54%` VALU (`-0,288 ms` stage 1). Chỉ còn kiểm nạp trực tiếp từ `.mi50` v2 khi chốt `P12`.
  3. **`P8-03` Phụ trợ & D2H (đã gộp 4-split & host mapped đơn)**: Đã gộp `attention_reduce_a8` ở `4` split (khi tắt LoRA) và dùng 1 ô host mapped. Đã loại `swiglu_a8_1pass` (1 CU), `post_norm` 256 luồng và gối đầu 2 graph. Mục tiêu hiệu chỉnh sát trần HBM2 (`19,66 ms` GEMV): cải thiện rõ rệt `p50`/`mean` qua A/B 10 cặp (`~44,5–46,0 tok/s` nếu tìm được hướng giảm `o_proj`/`down`, thay vì `47,5–49,5 tok/s`).
  4. **`P8-04` Multi-CU Split-K LoRA (phụ thuộc `P7-05`)**: Số `meepen = 25,07 tok/s (-14,5%)` trước đây đo trên mốc cũ `29,32 tok/s` (`+5,72 ms/tok`), nên phải re-baseline trên `c4fdc38+` trước bằng `tools/bench_baselines.py --suite lora`. Ưu tiên mở rộng `lora_a_proj_kernel` lên `Grid = (kSplits, m)` (`16` cho `o_proj`, `32` cho `down_proj`) **giữ FP32 trước** (đúng [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)); chỉ thử `BF16`/`FP16` + `fdot2` sau khi có cổng so KL/top-1 với FP32. Mục tiêu: overhead **`< 2,0%`** so với baseline tắt LoRA đo cùng phiên (bỏ mốc cứng lỗi thời `>= 45 tok/s`).

### Trụ cột `P9`: Attention Ngữ cảnh Dài — Tách riêng Adaptive & Lịch Cố định (Tier T1)

- **Tệp mục tiêu**: [wave_attention.hpp](../src/wave_attention.hpp), [kv_q4_kernels.hpp](../src/kv_q4_kernels.hpp), [prefill_attention.hpp](../src/prefill_attention.hpp), [attention.hpp](../src/attention.hpp).
- **Trạng thái & Kỹ thuật chính**:
  1. **`P9-04` Kiểm định chất lượng (ƯU TIÊN #1, gỡ phụ thuộc `P9-02/03`)**: Dùng `tools/eval_attention_quality.py` đo KL, cosine, PPL, top-1/top-5 trên tập holdout độc lập (`vi`/`en`/`py`) và Needle Recall `8K/32K/128K` (10%/50%/90%) với **KV thật do prefill tạo**. Quyết định giữ opt-in hay cân nhắc bật mặc định cho `--adaptive-split-k`.
  2. **`P9-01` SWA decode adaptive**: Đã đạt `0,702 ms/tok` (2-head FP32 từ 16 split). `fdot2` thẳng trượt sai số, `fdot2` bù hi/lo và 4-head không thắng. Còn mở để đạt `<= 0,55 ms/tok` bằng phương án khác.
  3. **`P9-02` Global Q4 decode adaptive**: Đã dời mốc 256 split lên `131.072` (`36,79 tok/s` @ `64K`, `12,75 tok/s` @ `1M`). Biến thể `gqa_tile_attention_q4` `fdot2`/`sdot4` lệch `38×–540×` và `1M` vẫn vượt ngân sách `40 ms/tok`. Mục tiêu `1M >= 25 tok/s` đòi hỏi hướng thuật toán mới bảo toàn sai số.
  4. **`P9-03` Prefill FA2 (`--adaptive-split-k`, ĐÃ ĐÓNG)**: Kernel `prefill_attention_fa2_s` (`TileQ=4, Block=512, 16w/CU, 62–63 VGPR, zero spill`, `TileK=64` cho `m >= 128` / `TileK=32` cho `16 <= m < 128`, `v_exp_f32` + zero-LDS DPP `dpp_sum_8`). Full prefill `8K`: **`479,00 tok/s`** (`>= 470`), `32K`: **`413,89 tok/s`**, `128K`: **`278,39 tok/s`** (`1,96×` probe `c512_p131072`: `4.742 → 2.417 ms`). `rocprofv3` `pos=32256, chunk=512`: Global ×13 `356,34 ms` (`VALUBusy=81,76%`, `MemUnitBusy=9,93%`), SWA ×39 `95,14 ms` (`LDSBankConflict=0,00`), tổng `1.357,07 ms` (nhanh hơn `llama.cpp` `1.735,42 ms` `1,28×`). Đạt toàn bộ gate: `verify-chunking` exact, `test-dflash` PASS, `dist` `mean_kl=0,000898`, `ppl_delta=-0,365%`, `top1/top5=100%`, needle `8K/32K` `6/6`, `128K` `1/1`. Xem [p9-06-fa2-prefill-mi50.json](results/p9-06-fa2-prefill-mi50.json).
  5. **`P9-06..P9-08` Tối ưu lịch cố định theo trace 52 layer**: Tập trung lần lượt vào Global prefill cố định (`975,06 ms`/chunk 512 — đã có FA2 opt-in thay thế hiệu quả), SWA decode cố định (`4,75 ms`/39 layer, 32 block/60 CU) và Global decode cố định (`11,19`/`37,16 ms`, barrier tile V).

### Trụ cột `P10`: Đại tu DFlash-2 v2 & Tích hợp `--serve` (Tier T2)

- **Tệp mục tiêu**: [engine.hpp](../src/engine.hpp), [dispatch_gemm.hpp](../src/dispatch_gemm.hpp), [w4a16_kernels.hpp](../src/w4a16_kernels.hpp), [dflash.hpp](../src/dflash.hpp), [dflash_kernels.hpp](../src/dflash_kernels.hpp), [muse_run.hip.cpp](../src/muse_run.hip.cpp), [server.py](../tools/server.py).
- **Lưu ý kỹ thuật đã rà soát**:
  - Mốc [p5-dflash-bench-mi50.json](results/p5-dflash-bench-mi50.json) đo trên **KV FP16** và target `27,8 tok/s` cũ; phải đo lại baseline trên `c4fdc38+` Global Q4 bằng `tools/bench_baselines.py --suite dflash`.
  - Trong [dispatch_gemm.hpp](../src/dispatch_gemm.hpp), `interleaved_gemv<Groups, M>` chỉ phục vụ **`M <= 4`**, còn `M = 5..16` đi qua `gemm_prefill<8/16, ...>` (không phải `interleaved_gemv` cho `M <= 8`).
  - `gfx906` **không có `fdot2` gốc cho BF16** (`v_dot2_f32_f16` chỉ hỗ trợ FP16); mọi phép ép BF16 → FP16 trong `dflash_attn_bf16_kernel` phải kiểm biên tràn `65504` và sai số `rel_l2 < 1e-5` so với `dflash_ref.py`.
  - Khi gộp `q/k/v` của drafter thành `qkv [6144, 6656]`, `commit_context` chỉ cần lát `k/v` (hàng `4096..6143`), không tính thừa `q`.
- **Kỹ thuật chính**:
  1. **`P10-01` Xóa nghẽn `target_verify` (gỡ phụ thuộc `P8-02/P9-02`)**: Cấp `ws_.split_states` cho `16 * max_decode_splits`, triển khai `wave_attention_verify` xử lý `M <= 16` trong 1 launch/lớp **giữ đúng lịch `splits_for(pos + t)` cho từng token khi block cắt ngang mốc đổi split**, tối ưu đường `gemm_prefill<8/16>` cho small-M verify và thêm `tiled_lm_head_verify_argmax<16>` không ghi `12,9 MB` logits.
  2. **`P10-02` Tăng tốc Drafter W4A16**: Upload pinned double-buffer, gộp `qkv` (slice `k/v` khi commit), repack W4 tile 128 hàng đọc `uint4` coalesced, nâng `dflash_attn_bf16_kernel` lên GQA 4 head + split-K (chỉ dùng `fdot2` sau khi qua parity BF16).
  3. **`P10-03` Device-resident Draft-Verify & HIP Graph**: Nối `d_draft_out_` vào `ws_.off_ids`, capture `draft_block` theo `block_size ∈ {4, 8, 16}`.
  4. **`P10-04` `AdaptiveDraftPolicy`**: Theo dõi EMA $\hat{\alpha}_{t+1} = 0,7 \hat{\alpha}_t + 0,3 (\text{accepted} / \text{proposed})$ chọn `block ∈ {16, 8, 4}` hoặc tạm nghỉ `8` bước khi $\hat{\alpha} < 0,18$. Mục tiêu VI/EN **`>= 98%`** tốc độ standalone đo cùng phiên; code hướng tới `85–110+ tok/s`.
  5. **`P10-05` Tích hợp `--serve` & HTTP (đã nối & xác minh)**: Mở `--assistant`/`--draft-block` (mặc định `adaptive`) trong `--serve` và `tools/server.py`, lưu/khôi phục 40 MiB SWA-2048 BF16 ring trong `SessionCache`/`KvTransfer` (cô lập LoRA & non-greedy, `all_greedy_exact_match=true`). `bench_agent --sessions 1,4 --max-tokens 64`: `43,21 → 74,93 tok/s` (`1,73×`, `elapsed -27,0%`) và `43,14 → 64,80 p50 / 74,68 p95` (`elapsed -25,6%`); `B1/B2` đạt **`123,61–124,06 tok/s` (`2,89×`)**. Xem [p10-05-serve-dflash-mi50.json](results/p10-05-serve-dflash-mi50.json).
  6. **`P10-06` Small-M GEMM `1bar_pf` + thử nghiệm Global Q4 FA2 verify đã gỡ**: Sửa dispatch `M=4/8/16` (`1bar_pf` + `gate_up` `2bar_pf`: `-3,27 ms/52L` `M=16` `gate_up`, `down M=4 1,22×`, `memcmp == 0`); bản thử từng dùng `fa2_t4_k32` (`63 VGPR`, `16w/CU`) cho Global Q4 verify `pos >= 8K, M >= 4` dưới `--adaptive-split-k` (`128K M=16`: `9,72 → 4,14 ms/L` = **`2,35×`**). `16K` thực tế: **`159,46 tok/s` (`3,96×` standalone `40,22`)**, `verify/cyc` `123,16 → 77,03 ms` (`-37,5%`), `eq=true`; `mean_kl=0,001176`, `top1/top5=1,0`. Xem [p10-06-verify-gemm16-fa2v-mi50.json](results/p10-06-verify-gemm16-fa2v-mi50.json).
  7. **`P10-07` DFlash-2 quick-wins (đã đóng)**: Short-tail guard (`rem_out <= 2` bước đơn có tap + commit; `rem_out <= 3` kẹp `<= 4`; `rem_out <= 7` kẹp `<= 8`), `dflash_topk_stage1_kernel` Wave64 shuffle-reduce + split `dflash_topk_stage2_merge_kernel` / `dflash_selector_walk_kernel` (`draft_selector_ms` giảm ~`2×`), và `FastF16Dequant=true` (`0x64006400`) trên 5 lệnh gọi nóng non-trace (`18/18` thắng, `draft_fwd -14,53%`, `draft_head -16,25%`, tổng `tok/s +4,21%`, `max_acc_drop=0,0000`, `all eq=true`). `py` adaptive đạt **`148,54 / 131,66 tok/s`** (`3,37× / 2,99×`); `bench_agent --vram-mib 4096`: `--max-tokens 64` **`81,03 tok/s`** (`s=1`) / **`70,10 p50 / 80,82 p95`** (`s=4`), `--max-tokens 2` **`42,58–42,78 tok/s`**. Xem [p10-07-dflash-quickwins-mi50.json](results/p10-07-dflash-quickwins-mi50.json).

### Trụ cột `P11`: Tier-1 HBM2 Session Cache, Coalesced DMA & Batched Decode (Tier T3/T2, `ADR-0002`)

- **Tệp mục tiêu**: [ADR-0002](adr/ADR-0002-tiered-kv-and-batched-decode.md), [kv_transfer.hpp](../src/kv_transfer.hpp), [session_cache.hpp](../src/session_cache.hpp), [workspace.hpp](../src/workspace.hpp), [engine.hpp](../src/engine.hpp), [muse_run.hip.cpp](../src/muse_run.hip.cpp), [server.py](../tools/server.py).
- **Kỹ thuật chính**:
  1. **`P11-01` (ĐÃ ĐÓNG)**: Đã chấp nhận `ADR-0002`; mở rộng `WorkspacePlan` hỗ trợ `--batch-slots S` (`1..8`) và `--kv-cache-vram-mib` (`162,5 MiB/slot` ở `16K, chunk=512`; `227,5 MiB/slot` ở `32K, chunk=512`).
  2. **`P11-02` (ĐÃ ĐÓNG)**: `KvTransfer::copy_blocks` dùng pool pinned L2 `2 GiB` (zero-memcpy DMA) + `2 MiB` DDIO staging dự phòng + `kv_scatter_gather_planes_kernel` xoay chunk tránh bank camping (**`726,75 GB/s` / `0,319 ms` 8K**). `bench_sessions --tokens 8192 --vram-mib 0`: **`restore_ms p50 = 9,862 ms` (`11,75 GB/s`, `3,06×`)**.
  3. **`P11-03` (ĐÃ ĐÓNG)**: `VramSlab` L1 pool HBM2 tràn LRU xuống L2 DDR4 RAM (`logits` và assistant ring D2D). `bench_sessions --tokens 8192 --vram-mib 4096`: **`restore_ms p50 = 0,495–0,572 ms`** (`ttft 1,04–1,12 ms`); `128K` L1 hit **`2,483 ms`** vs L2 **`53,890 ms`** (`21,7×`). Xem [p11-02-03-vram-cache-mi50.json](results/p11-02-03-vram-cache-mi50.json).
  4. **`P11-04` & `P11-05` (Tạm hoãn cho single-user `B=1`)**: `enqueue_batched_decode_step(B)` (`B ∈ {1..8}`, HIP Graph `B_pad ∈ {1, 2, 4, 8}`) và lập lịch continuous batching; giữ mở khi cần phục vụ nhiều người dùng đồng thời.

### Trụ cột `P12`: GEMM `<= 64 VGPR` (16 Wave/CU) & Container `.mi50` v2 (Tier T3/T2, `ADR-0003`)

- **Tệp mục tiêu**: [ADR-0003](adr/ADR-0003-prerepacked-container-v2.md), [gemm.hpp](../src/gemm.hpp), [dispatch_gemm.hpp](../src/dispatch_gemm.hpp), [container.hpp](../src/container.hpp), [weight_upload.hpp](../src/weight_upload.hpp), [convert.py](../tools/convert.py), [convert_assistant.py](../tools/convert_assistant.py), [audit_artifact.py](../tools/audit_artifact.py), [tune_prefill.py](../tools/tune_prefill.py).
- **Kỹ thuật chính**:
  1. **`P12-01` GEMM prefill `gfx906` (ĐÃ ĐÓNG)**: Đã bác bỏ `64x32_2x2` (`512` thread, `16,8 TOPS`) và xác nhận `62 VGPR / 16w/CU` (`p0_u1cg_p1_lb4`, `841,15 ms`) chậm hơn `84 VGPR / 12w/CU`. Thay vào đó, `lt4_a0w1_pv` (`Pad=0`, `a_lds/w_lds[2][4][4][64]` XOR-swizzle `r = row ^ (c << 3)`, `ds_write2st64_b32`, `uint2` W4, hoisted ptrs, split `load_a`/`load_w`, `uint4` `Params`, `0 spill`) triệt sạch `LDSBankConflict` (`8,18 → 0,00`), đạt `32,56 TOPS` `gate_up`, **`+10,36–12,19%`** A/B xen kẽ (`8K: 519,81 tok/s`, `32K: 446,71 tok/s`, `gemm_prefill` `32K`: `837,16 → 753,93 ms`, tổng GPU `1.270,66 ms`, `power_mean=169,39 W`, `SCLK p50=1427 MHz`, `ecc_ok=true`). Xem [p12-01-gemm-prefill-mi50.json](results/p12-01-gemm-prefill-mi50.json).
  2. **`P12-04` Tách độc lập lên `v1` trước (`1 FD + pread + parallel SHA-256`)**: Số đo thực tế trên `v1` (`bench_load.py --breakdown`, warm) xác nhận GPU `repack_projection` chỉ tốn **`81,74 ms` (2,2%)**; khi tắt `--verify-sha`, **`read_ms = 2.703,91 ms` (74,2%, `5,31 GB/s`)** chi phối; khi bật `--verify-sha`, **SHA-256 đơn luồng mất `81.670,11 ms` (96,1%, `0,18 GB/s`)**. Ưu tiên `1 FD + pread` 4 luồng + song song hóa/tăng tốc SHA-256 trước khi chốt `P12-02`; dùng đọc căn block `4096 B` nếu bật `O_DIRECT` để tránh lỗi `EINVAL`.
  3. **`P12-02` & `P12-03` Container `.mi50` v2 (gỡ phụ thuộc vòng `P8-02`)**: Định dạng v2 lưu sẵn `weight_group<128>` (target, `lm_head` `202.112` hàng, assistant `qkv` gộp), giữ tương thích 100% với v1 và kiểm đảo bit với Safetensors Meta.

### Trụ cột `P13`: Quản lý Điện năng 178 W & Xung nhịp DPM trên MI50 (Tier T1)

- **Tệp mục tiêu**: [tools/mi50_telemetry.py](../tools/mi50_telemetry.py), `tools/tune_mi50_clocks.py` (mới), [tools/verify_optimization_gates.py](../tools/verify_optimization_gates.py), [BUILD.md](BUILD.md).
- **Kỹ thuật chính**:
  1. **`P13-01`**: Sampler sysfs `20 ms` đọc `pp_dpm_sclk/mclk/fclk`, `hwmon/power1_input` (dự phòng `power1_average`), `in0_input` (`vddgfx`), `temp1/2/3`, và toàn bộ `ras/*_err_count`; xuất `J/tok`, `tok/J` và lỗi ngay nếu `ecc_delta > 0`.
  2. **`P13-02`**: Đo A/B `FCLK` DPM7 (`1278 MHz`) vs DPM6 (`1080 MHz`) kèm telemetry `SCLK`/Power dưới trần `178,0 W` (kiểm tra nguy cơ tăng FCLK làm giảm SCLK ở pha compute-bound `pp512`).
  3. **`P13-03`**: Vì bộ đếm ECC không phát hiện được Silent Data Corruption (SDC) trong VALU khi hạ điện áp, kiểm định undervolt bắt buộc chạy vòng lặp nhiệt bão hòa `tools/verify_optimization_gates.py --profile undervolt-sdc` (đối chiếu SHA-256 đầu ra khớp 100% qua nhiều vòng + `0` lỗi ECC mới).

---

## 4. Ma trận Nghiệm thu & Cổng Kiểm chứng Bắt buộc

| Giai đoạn | Tier | Mốc tham chiếu (`c4fdc38` trừ ghi chú) | Mục tiêu sau nghiệm thu | Lệnh kiểm chứng chính |
|---|---|---|---|---|
| **P8** | T1 | Decode `44,0–44,1 tok/s`; LoRA re-baseline `meepen=34,91` (`+26,35%`) | Decode sát trần HBM2 (`~44,5–46,0`); `P8-04` Split-K v2 **`meepen=41,57` (`+6,13%`, giảm 4,30×)**; cần fusion nếu ép `< 2%` | `muse-norm`, `muse-lm-head`, `muse-run --test-graph --test-lora`, `bench_baselines.py --suite lora` |
| **P9** | T1 | Fixed `32K/128K`: `26,3/15,6`; Adaptive: `39,3/32,2`, `64K`: `36,8`, `1M`: `12,8`, `pp8K`: `404,7` | **`P9-03/04/05` ĐÓNG**: FA2 `pp8K=479,0`, `pp32K=413,9`, `pp128K=278,4 tok/s`; KL `0,000898`, PPL `-0,365%`, needle `9/9`; `P9-06..08` (lịch cố định) mở | `eval_attention_quality.py`, `profile-layers.sh`, `muse-attn`, `muse-kv-q4` |
| **P10** | T2 | Re-baseline Q4 [p10-01-dflash-baseline-mi50.json](results/p10-01-dflash-baseline-mi50.json): fixed `py=64,69`, adaptive `py=62,99` | **`P10-01..07` ĐÓNG**: `py` adaptive **`131,66–148,54 tok/s`** (`2,99–3,37×`), `16K` **`159,46` (`3,96×`)**, `bench_agent --vram-mib 4096` **`81,03`** (`tok64`) / **`42,58–42,78`** (`tok2`), `all eq=true` | `muse-w4a16`, `muse-run --test-dflash --bench-dflash`, `bench_baselines.py --suite dflash`, `test_server.py` |
| **P11** | T3/T2 | Restore 8K `30,2 ms`; Decode tuần tự `B=1` (`~40 tok/s`) | **`P11-01..03` ĐÓNG**: `ADR-0002` `Đã chấp nhận`, `8K` L2 **`9,86 ms`** (`11,75 GB/s`, `3,06×`), `8K` L1 **`0,495–0,572 ms`** (`726,75 GB/s` D2D), `128K` L1 **`2,483 ms`** (`21,7×`); `P11-04/05` tạm hoãn cho `B=1` | `session-cache-test`, `--verify-cache 32768`, `bench_sessions.py`, `bench_agent.py` |
| **P12** | T3/T2 | `gemm_prefill<64,64>` `82 VGPR` (12 wave/CU); Load `9,31 s` cold / `3,64 s` warm (`84,96 s` w/ SHA) | **`P12-01` ĐÓNG**: `lt4_a0w1_pv` (`84 VGPR, 0 spill, LDSBank=0,00`), **`+10,4–12,2%`** A/B (`8K=519,81`, `32K=446,71 tok/s`); **`P12-04` ĐÓNG**: `warm_sha=6,76 s` (`12,6×`), `warm=2,72 s`, `cold_direct_io=9,93 s` (`92%` trần NVMe `1,80 GB/s`) | `verify_optimization_gates.py --profile isa`, `mi50_telemetry.py`, `bench_load.py --breakdown`, `audit_artifact.py` |
| **P13** | T1 | `pp512 SCLK 1488–1545 MHz` @ `178 W`; đã có sysfs `power1_input` | **`P13-01` ĐÓNG** (`0 ECC`); còn `P13-02` A/B `FCLK 1278` & `P13-03` `undervolt-sdc` | `mi50_telemetry.py`, `tune_mi50_clocks.py --inspect`, `verify_optimization_gates.py --profile undervolt-sdc` |

---

## 5. Bộ công cụ kiểm chứng trước triển khai (Verification Affordances)

| # | Công cụ | Vai trò & Mục tiêu | Vòng đời |
|---|---|---|---|
| **A1** | [tools/eval_attention_quality.py](../tools/eval_attention_quality.py) | Cổng `P9-04`: KL, cosine, PPL, top-1/top-5 holdout + Needle Recall `8K/32K/128K` trên KV thật, xuất phán quyết `established`/`limited`/`refuted` | Durable |
| **A2** | [tools/bench_load.py](../tools/bench_load.py) (`--breakdown`) | Phân rã `open`/`read`/`sha256`/`h2d`/`norms`/`verify_rb`/`repack` và tốc độ GB/s cho `P12-04`/`ADR-0003` | Durable |
| **A3** | [tools/bench_baselines.py](../tools/bench_baselines.py) | Chụp mốc `c4fdc38+` mới nhất cho `dflash` (Q4), `lora` và `startup` kèm metadata commit + telemetry | Temporary / Snapshot |
| **A4** | [tools/mi50_telemetry.py](../tools/mi50_telemetry.py) | Lấy mẫu sysfs `20 ms`, `J/tok`, `tok/J`, `SCLK` p50/min và kiểm delta `ras/*_err_count` | Durable |
| **A5** | [tools/verify_optimization_gates.py](../tools/verify_optimization_gates.py) | Orchestrator cổng `host`, `isa` (phân loại vách đá VGPR), `gpu-smoke` và `undervolt-sdc` | Durable |
