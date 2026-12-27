# P8 · Tối ưu trần decode M=1 và LoRA đa-CU

[Bảng tiến độ](README.md) · [Lộ trình MI50](../MI50_OPTIMIZATION_ROADMAP.md#trụ-cột-p8-vắt-kiệt-trần-m1-decode--gpu-lora-đa-cu-tier-t1) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Giữ nguyên hợp đồng số học `grouped` W4A8 (`ADR-0001`). Mọi tối ưu thay đổi thứ tự cộng FP32 phải giữ dưới `--adaptive-split-k` cho đến khi kiểm định parity. Xác nhận 0 register spill trên `gfx906`.

## P8-01

**Coalescing 2-wave cho o_proj**

Phụ thuộc: P4-05

- [ ] Tìm phương án đọc liền khối zero-LDS cho `o_proj` (đã bác bỏ 2-wave gộp LDS do chậm hơn `26,69 -> 33,69 µs`).
- [ ] Kiểm tra 0 spill trên `tools/check-isa.sh`, đối chiếu đầu ra với `gemm_ref` và kiểm thử `muse-gemm --check-interleaved` cho `M=1..4`.
- [ ] Đo `rocprofv3` cùng phiên so trực tiếp với kernel 1-wave hiện tại (ghi rõ có tính metadata hay không) và đo A/B toàn bước trên MI50.

Bằng chứng: 27/12/2026 · [Thử nghiệm 2-wave](../results/p8-mi50.md) giữ thứ tự FP32 làm tăng thời gian từ 26,69 lên 33,69 µs. Giữ kernel 1-wave. P8-01 còn mở để tìm phương án nhanh hơn.

## P8-02

**Đệm 64 hàng, repack và giảm tổng DPP cho lm_head**

Phụ thuộc: P4-05

- [ ] Cấp phát vùng `lm_head` đệm 64 hàng bằng 0 lên `202.112` hàng và chạy `repack_projection` theo tile 128 hàng (tương thích cả v1 lẫn pre-repacked).
- [x] Cập nhật `tiled_lm_head_greedy_stage1` dùng `weight_group<128>`, tải `Params` đồng nhất và thay `__shfl_down` bằng 3 bước DPP `0x104/0x102/0x101`.
- [x] Xác minh bit-exact với đường greedy cũ trên toàn vocab `202.048`, `VALUUtilization > 98%` và đo độ trễ `lm_head` giảm `>= 0,18 ms`.

Bằng chứng: 27/12/2026 · [Kết quả MI50](../results/p8-mi50.md) đạt 99,54% VALU và giảm 0,288 ms ở stage 1. Đã đệm và repack v1 trên GPU, dùng chung layout với DFlash-2. Còn kiểm nạp trực tiếp tệp pre-repacked v2 khi triển khai P12.

## P8-03

**Hợp nhất reduce-A8, SwiGLU 1-pass, post-norm thanh ghi và pinned D2H**

Phụ thuộc: P8-01, P8-02

- [ ] Gộp `attention_splitk_reduce + attention_a8` thành `attention_reduce_a8` và `batched_swiglu_stage1/stage2` thành `swiglu_a8_1pass` giữ thanh ghi (chỉ ghi trung gian khi bật LoRA/trace).
- [ ] Loại bỏ buffer LDS `s[6656]` trong `batched_post_norm_res_pre_norm_a8` (nhánh `StrictOrder=true` dùng `reg[26]`, nhánh `false` dùng warp shuffle) và chuyển D2H decode sang vòng pinned `hipHostMalloc` 2 bước gối đầu.
- [ ] Chạy `muse-norm`, `muse-attn`, `muse-run --test-graph` và đo A/B 10 cặp xác nhận cải thiện `p50`/`mean` rõ rệt sát trần HBM2 (giữ an toàn EOS/SWA/RNG; mục tiêu cũ `47,5–49,5 tok/s` vượt trần `19,66 ms` GEMV).

Bằng chứng: 27/12/2026 · [Phản biện và điều kiện thử lại](../P8_REVIEW.md) · [A/B và kiểm tra P8-03](../results/p8-03-mi50.md). Đã gộp attention 4 split khi tắt LoRA và ghi ID vào một ô host mapped. Giữ SwiGLU hai bước, post-norm lịch cũ và đồng bộ sau từng token. Các tiêu chí gộp nhiều yêu cầu vẫn mở.

## P8-04

**Split-K đa-CU và fdot2 BF16/FP16 cho GPU LoRA**

Phụ thuộc: P7-05

- [x] Re-baseline LoRA trên `c4fdc38+` (`tools/bench_baselines.py --suite lora`), mở rộng `lora_a_proj_kernel` lên `Grid = (kSplits, M)` phủ 16–32 khối trên 60 CU giữ FP32 trước (thử BF16/FP16 + `fdot2` chỉ khi qua cổng KL/top-1 vs FP32).
- [x] Chạy `./build-native-hip/lora-test` và `muse-run --test-lora` xác nhận parity với `strength=0`, chuyển nóng adapter và `PrefixKey` cách ly không đổi.
- [ ] Đo `tools/eval_lora_gpu.py` và A/B cùng phiên xác nhận adapter rank-8 (`meepen`) có overhead `< 2,0%` so với baseline `off` đo cùng phiên.

Bằng chứng: 27/12/2026 · Re-baseline trên `f31f23f` ([before](../results/p8-04-lora-baseline-mi50.json)): `off=44,11 tok/s`, `AtomicChat=41,89 (+5,30%, +1,201 ms)`, `mrfakename=40,70 (+8,38%, +1,899 ms)`, `meepen=34,91 (+26,35%, +5,974 ms)`. Đã triển khai pure FP32 Split-K v2 (`lora_a_proj_splitk_kernel` lưới `(splits, rank, M)` Wave64 zero-LDS = `128`/`312` block; `lora_b_add_splitk_kernel` Wave64 zero-LDS `__shfl_xor` + `float2`). `check-isa.sh`: `muse_run` `102` kernel Wave64, zero spill. `lora-test` và `muse-run --test-lora` đạt toàn bộ (`lora_parity_ok=true`, `zero_strength_exact=true`, `live_switch_exact=true`, `dflash_unaffected=true`). [eval_lora_gpu](../results/p8-04-lora-eval-mi50.json) và [after](../results/p8-04-lora-after-mi50.json): `off=44,12 tok/s`, `AtomicChat=42,90 (+2,84%, +0,645 ms)`, `mrfakename=42,71 (+3,30%, +0,748 ms)`, `meepen=41,57 (+6,13%, +1,390 ms)` — **giảm 4,30× overhead** (từ `+5,974 -> +1,390 ms`). Giữ mục 3 mở vì `meepen` (`+6,13%`) vẫn vượt `< 2,0%` do giới hạn `208` launch/token (`208 × 1,46 µs ≈ 0,30 ms` sàn empty launch + `59,3 MiB` trọng số + RMW `d_o_out`/`d_down`); cần fusion vào norm/residual nếu muốn kéo gần `2%`.
