# P10 · Đại tu DFlash-2 v2 và tích hợp serve

[Bảng tiến độ](README.md) · [Lộ trình MI50](../MI50_OPTIMIZATION_ROADMAP.md#trụ-cột-p10-đại-tu-dflash-2-v2--tích-hợp---serve-tier-t2) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Xóa phân mảnh verify `count=1`, repack và capture HIP Graph cho drafter W4A16, bổ sung điều chỉnh block động theo tỷ lệ chấp nhận và hỗ trợ `--assistant` trong `--serve`/`tools/server.py` với parity greedy 100%.

## P10-01

**Gộp batch verify attention, small-M GEMV và verify argmax**

Phụ thuộc: P5-08

- [ ] Re-baseline DFlash-2 trên `c4fdc38+` Global Q4 (`tools/bench_baselines.py --suite dflash`), mở rộng `WorkspacePlan::split_states` cho `16 * max_decode_splits` và viết `wave_attention_verify` xử lý trọn block `M <= 16` trong 1 launch/lớp kèm mặt nạ nhân quả và giữ đúng lịch `splits_for(pos + t)` khi cắt ngang mốc đổi split.
- [ ] Tối ưu small-M verify trên đường thực tế `gemm_prefill<8/16>` (ghi chú: `interleaved_gemv` chỉ dùng cho `M <= 4`) và thêm `tiled_lm_head_verify_argmax<16>` xuất thẳng 16 ID không qua buffer logits VRAM.
- [ ] Chạy `muse-run --test-dflash` xác nhận 100% greedy parity qua biên SWA 2048 và mốc đổi split, đồng thời đo `target_verify_ms` giảm `>= 35%`.

Bằng chứng: 27/12/2026 · Đã chụp baseline Global Q4 mới trên `f31f23f` ([p10-01-dflash-baseline-mi50.json](../results/p10-01-dflash-baseline-mi50.json)): fixed `vi=30,93/38,38`, `en=28,53/36,52`, `py=64,69/61,09 tok/s` (`standalone=43,67–43,84`); adaptive `vi=25,63/31,60`, `en=28,95/38,89`, `py=62,99/60,33 tok/s` (`standalone=43,95–44,09`), toàn bộ `greedy_exact_match=true`. Chưa triển khai `wave_attention_verify` hay `tiled_lm_head_verify_argmax<16>`.

## P10-02

**Repack W4A16, gộp QKV và GQA split-K fdot2 cho drafter**

Phụ thuộc: P5-08

- [ ] Ghép `q/k/v` của 5 lớp assistant thành `qkv [6144, 6656]` (riêng `commit_context` chỉ tính/lát hàng `k/v [4096..6143]`), repack toàn bộ ma trận W4 của drafter theo tile 128 hàng và viết kernel `w4a16_repacked_gemm` đọc `uint4` coalesced.
- [ ] Nâng cấp `dflash_attn_bf16_kernel` sang GQA 4 Q head/KV head dùng chung LDS + split-K trên SWA-2048 (lưu ý `gfx906` không có `fdot2` BF16 gốc; chỉ thử ép FP16 sau khi kiểm biên tràn `65504` và `rel_l2 < 1e-5`).
- [ ] Chạy `muse-w4a16` và `tools/check_dflash_trace.py` xác nhận giữ nguyên sai số BF16 (`rel_l2 < 1e-5`), thời gian `draft_fwd_ms + draft_head_ms` giảm `>= 3x`.

## P10-03

**Chuyển tiếp draft-verify trên GPU và HIP Graph cho drafter**

Phụ thuộc: P10-01, P10-02

- [ ] Thêm kernel `dflash_pack_verify_ids` ghép `[anchor, d_draft_out_]` trực tiếp vào `ws_.off_ids`, loại bỏ đồng bộ `hipStreamSynchronize` giữa drafter và verifier.
- [ ] Capture toàn bộ hàm `draft_block` vào `hipGraphExec_t` riêng theo `block_size ∈ {4, 8, 16}` và vị trí thiết bị `d_ctx_len_`.
- [ ] Kiểm `muse-run --test-dflash` (gồm ép từ chối ngay, giữa block, nhận hết và rollback qua 2048) khớp tuyệt đối với target đơn.

## P10-04

**Điều khiển kích thước block động theo EMA tỷ lệ chấp nhận**

Phụ thuộc: P10-03

- [ ] Triển khai `AdaptiveDraftPolicy` cập nhật EMA tỷ lệ chấp nhận để chọn `block ∈ {16, 8, 4}` hoặc tạm nghỉ drafter `8` bước (chỉ chạy target + commit tap) khi tỷ lệ `< 0,18`.
- [ ] Bổ sung bộ test host/MI50 cho chuyển trạng thái `16 -> 8 -> 4 -> bypass -> 4` bảo đảm khớp greedy 100% ở mọi bước chuyển.
- [ ] Đo `muse-run --bench-dflash` trên Python/EN/VI xác nhận code đạt `85–110+ tok/s` và VI/EN đạt `>= 98%` tốc độ standalone đo cùng phiên.

## P10-05

**Tích hợp DFlash-2 và snapshot SWA ring vào serve và HTTP gateway**

Phụ thuộc: P10-04

- [ ] Nối `DFlashDrafter` vào vòng lặp `--serve` của `src/muse_run.hip.cpp` khi bật `--assistant` và request chạy greedy (`temp <= 0` hoặc `top_k == 1`), stream ngay các token đã xác minh.
- [ ] Mở rộng `SessionCache::State` và `KvTransfer` để lưu/khôi phục 40 MiB SWA-2048 BF16 ring của assistant khi chuyển phiên và hủy trạng thái drafter nếu đổi adapter/cấu hình.
- [ ] Bổ sung cờ `--assistant` vào `tools/server.py` và kiểm tra qua `tests/test_server.py` cùng benchmark coding agent (`tools/bench_agent.py`).
