# P10 · Đại tu DFlash-2 v2 và tích hợp serve

[Bảng tiến độ](README.md) · [Lộ trình MI50](../MI50_OPTIMIZATION_ROADMAP.md#trụ-cột-p10-đại-tu-dflash-2-v2--tích-hợp---serve-tier-t2) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Xóa phân mảnh verify `count=1`, repack và capture HIP Graph cho drafter W4A16, bổ sung điều chỉnh block động theo tỷ lệ chấp nhận và hỗ trợ `--assistant` trong `--serve`/`tools/server.py` với parity greedy 100%.

## P10-01

**Gộp batch verify attention, small-M GEMV và verify argmax**

Phụ thuộc: P5-08

- [x] Re-baseline DFlash-2 trên `c4fdc38+` Global Q4 (`tools/bench_baselines.py --suite dflash`), mở rộng `WorkspacePlan::split_states` cho `16 * max_decode_splits` và viết `wave_attention_verify` xử lý trọn block `M <= 16` trong 1 launch/lớp kèm mặt nạ nhân quả và giữ đúng lịch `splits_for(pos + t)` khi cắt ngang mốc đổi split.
- [x] Tối ưu small-M verify trên đường thực tế `gemm_prefill<8/16>` (ghi chú: `interleaved_gemv` chỉ dùng cho `M <= 4`) và thêm `tiled_lm_head_verify_argmax<16>` xuất thẳng 16 ID không qua buffer logits VRAM.
- [ ] Chạy `muse-run --test-dflash` xác nhận 100% greedy parity qua biên SWA 2048 và mốc đổi split, đồng thời đo `target_verify_ms` giảm `>= 35%`.

Bằng chứng: 27–28/12/2026 · Baseline Global Q4 trên `f31f23f` ([p10-01-dflash-baseline-mi50.json](../results/p10-01-dflash-baseline-mi50.json)) vs sau `P10-01` ([p10-01-dflash-after-mi50.json](../results/p10-01-dflash-after-mi50.json)). Đã triển khai `WorkspacePlan::split_states` cho `min(m, 16) * max_decode_splits`, `wave_attention_verify<KV, Heads>` (bỏ `count=1`, giữ đúng `splits_for(pos + t)`), `gemm_splitg_smallm` 2-barrier in-block Split-K (`int32` exact, `memcmp==0`, zero spill, `47–58 VGPR` = `16w/CU`; `M=8` `54,42 → 32,35 ms`, `M=16` `67,61 → 47,18 ms`), và `VerifyArgmaxStore` + `launch_lm_head_verify_argmax_stage1` không ghi `12,9 MiB` logits VRAM (`M=8`: `2,07 → 1,87 ms`, `M=16`: `2,21 ms`). Kiểm chứng pass toàn bộ: `check-isa.sh` 10/10 Wave64 zero spill, `ctest` 16/16, Python `unittest` 124 OK (skipped=5), `--check-interleaved` exact, `--verify-chunking 513` `rel_l2=0`, `verify_gpu_trace` `top1=[51986,51986]`, `gpu-smoke` pass, `--test-dflash` `greedy_exact_match=true` và `ring_wrap_2048_exact=true` trên short fixed/adaptive và `pos=508`/`2044` adaptive (`block16=126,50 tok/s` tại `2044`). `bench_baselines.py --suite dflash` (`greedy_exact_match=true` tất cả): **Fixed** `vi` `dflash_8` `38,38 → 49,27 tok/s` (`+28,4%`, `1,13×`, `verify -29,8%`), `dflash_16` `30,93 → 34,97` (`verify -17,0%`); `en` `dflash_8` `36,52 → 46,79` (`+28,1%`, `1,07×`, `verify -29,6%`), `dflash_16` `28,53 → 32,24` (`verify -16,9%`); `py` `dflash_8` `61,09 → 78,53` (`+28,5%`, `1,79×`, `verify -30,1%`), `dflash_16` `64,69 → 73,16` (`verify -17,2%`). **Adaptive** `vi` `dflash_8` `31,60 → 41,74` (`+32,1%`, `verify -32,7%`), `dflash_16` `25,63 → 30,30` (`verify -22,4%`); `en` `dflash_8` `38,89 → 51,36` (`+32,1%`, `1,16×`, `verify -32,6%`), `dflash_16` `28,95 → 34,28` (`verify -22,6%`); `py` `dflash_8` `60,33 → 78,65` (`+30,4%`, `1,79×`, `verify -31,5%`), `dflash_16` `62,99 → 73,02` (`verify -20,1%`). `rocprofv3 --kernel-trace` (`M=16`, `--adaptive-split-k`): short `72,38 → 60,88 ms` (`-15,9%`), `pos >= 2048` (`2195 → 633` kernel, `-71,2%` launch) `93,49 → 74,11 ms` (`-20,7%`, `wave_attention_verify` `13,07 ms` + `reduce` `1,24 ms` vs `21,66 ms` trước). Chưa đạt ngưỡng `>= 35%` `target_verify_ms` nên giữ mở mục thứ 3 (dư địa tiếp theo: share K/V giữa các token trong `wave_attention_verify` tại `pos >= 2048` và tối ưu `M=16` `gate_up` `24,49 ms`).

## P10-02

**Repack W4A16, gộp QKV và GQA split-K fdot2 cho drafter**

Phụ thuộc: P5-08

- [x] Ghép `q/k/v` của 5 lớp assistant thành `qkv [6144, 6656]` (riêng `commit_context` chỉ tính/lát hàng `k/v [4096..6143]`), repack toàn bộ ma trận W4 của drafter theo tile 128 hàng và viết kernel `w4a16_repacked_gemm` đọc `uint4` coalesced.
- [x] Nâng cấp `dflash_attn_bf16_kernel` sang GQA 4 Q head/KV head dùng chung LDS + split-K trên SWA-2048 (lưu ý `gfx906` không có `fdot2` BF16 gốc; chỉ thử ép FP16 sau khi kiểm biên tràn `65504` và `rel_l2 < 1e-5`).
- [ ] Chạy `muse-w4a16` và `tools/check_dflash_trace.py` xác nhận giữ nguyên sai số BF16 (`rel_l2 < 1e-5`), thời gian `draft_fwd_ms + draft_head_ms` giảm `>= 3x`.

Bằng chứng: 28/12/2026 · Sau `P10-01` ([p10-01-dflash-after-mi50.json](../results/p10-01-dflash-after-mi50.json)) vs sau `P10-02` ([p10-02-dflash-after-mi50.json](../results/p10-02-dflash-after-mi50.json)). Đã triển khai upload pinned staging (`hipHostMalloc` RAII), ghép `qkv [6144, 6656]` (lát `kv [2048, 6656]` tại offset `4096` trong `commit_context`), repack tại chỗ qua buffer tạm `16 MiB` theo `weight_group<128>` cho `fc` và 5 lớp `{qkv, o, gate_up, down}`, `w4a16_splitg_fdot2` (`SplitG=4`, giảm nửa `w_lds` xuống `9,5–12,5 KiB` / `16 waves/CU`, `57–64 VGPR`, zero spill, 1 barrier epilogue, giải nén FP32 `round_bf16_dev((q+o)*s)` -> `cvt_pkrtz` exact `rel_l2 = 8,6e-7..1,12e-6`; thử `magic 0x64006400` packed-FP16 nhanh hơn nhưng `rel_l2 = 1,1e-3..2,0e-3 > 1e-5` nên giữ nhánh FP32 exact), `bf16_direct_fdot2` cho `conv_proj`/`sel_proj`, và `dflash_attn_gqa4_fdot2_kernel<1|8|16>` dùng chung K/V trong LDS + `dflash_dpp_sum64` + `dflash_attn_splitk_reduce_bf16_kernel`. Kiểm chứng pass toàn bộ: `check-isa.sh` 10/10 Wave64 zero spill (`w4a16`: 31 kernel, `muse_run`: 130 kernel, `w4a16.isa` có `v_dot2_f32_f16`), `ctest` 16/16, Python `unittest` 124 OK (`skipped=5`), `muse-w4a16` toàn bộ `parity_rel_l2_ok:true` (gồm nhánh repacked `kProjectionRows` ở `M=1,4,7,8,15,16`), `tools.check_dflash_trace` `TRACE PARITY PASS` exact drafts trên trọng số Meta thật (`block16`: `max_rel_l2=9,87e-3`, `logits=2,15e-3`; `block8`: `max_rel_l2=8,99e-3`, `logits=2,59e-3`), `--test-dflash` short fixed (`block16=134,39`, `block8=114,13 tok/s`) và adaptive (`block16=134,12`, `block8=114,45 tok/s`) cùng `--bench-dflash` adaptive `pos=508` (`block16`: `fwd=11,47`, `head=4,58 ms/cyc`) và `pos=2044` (`block16`: `fwd=13,79`, `head=4,61 ms/cyc`) đều `greedy_exact_match=true`, `ring_wrap_2048_exact=true`, `forced_cases_exact=true`, `refused_non_greedy=true`. `bench_baselines.py --suite dflash` (`greedy_exact_match=true` tất cả): **Fixed** `vi` `dflash_16` `34,97 → 42,84 tok/s` (`0,98×`, `fwd+head 1192,6→568,6 ms` = **`2,10×`**, `commit 92,2→48,7`), `dflash_8` `49,27 → 55,78` (`1,27×`, `747,3→483,4` = **`1,55×`**); `en` `dflash_16` `32,24 → 39,45` (`2,10×`), `dflash_8` `46,79 → 53,08` (`1,21×`, `1,55×`); `py` `dflash_16` `73,16 → 90,13` (**`2,05×`**, `224,3→106,8` = **`2,10×`**), `dflash_8` `78,53 → 89,27` (**`2,03×`**, `1,54×`). **Adaptive** `vi` `dflash_16` `30,30 → 37,15` (`2,10×`), `dflash_8` `41,74 → 47,36` (`1,07×`, `1,55×`); `en` `dflash_16` `34,28 → 42,05` (`2,10×`), `dflash_8` `51,36 → 58,37` (**`1,32×`**, `1,54×`); `py` `dflash_16` `73,02 → 90,05` (**`2,05×`**, `2,10×`), `dflash_8` `78,65 → 89,44` (**`2,03×`**, `1,54×`). Chưa đạt ngưỡng `>= 3x` `draft_fwd_ms + draft_head_ms` (`2,10×` trên `dflash_16`, `1,55×` trên `dflash_8`) nên giữ mở mục thứ 3; dư địa kế tiếp: giải nén `magic 0x64006400` FP16 (nếu kiểm định chất lượng T2 cho phép `rel_l2 ~ 1,5e-3`), gộp top-16 vào `draft_head` bỏ ghi `12,1 MiB` logits VRAM, và chuyển sang `P10-03` (GPU handoff + HIP Graph cho drafter).

## P10-03

**Chuyển tiếp draft-verify trên GPU và HIP Graph cho drafter**

Phụ thuộc: P10-01, P10-02

- [x] Thêm kernel `dflash_pack_verify_ids` ghép `[anchor, d_draft_out_]` trực tiếp vào `ws_.off_ids`, loại bỏ đồng bộ `hipStreamSynchronize` giữa drafter và verifier.
- [x] Capture toàn bộ hàm `draft_block` vào `hipGraphExec_t` riêng theo `block_size ∈ {4, 8, 16}` và vị trí thiết bị `d_ctx_len_`.
- [ ] Kiểm `muse-run --test-dflash` (gồm ép từ chối ngay, giữa block, nhận hết và rollback qua 2048) khớp tuyệt đối với target đơn.

Bằng chứng: 28/12/2026 · Sau `P10-02` ([p10-02-dflash-after-mi50.json](../results/p10-02-dflash-after-mi50.json)) vs sau `P10-03` ([p10-03-dflash-after-mi50.json](../results/p10-03-dflash-after-mi50.json)). Đã thêm `PinnedBuffer` RAII (`src/device.hpp`), `dflash_attn_splits`, `dflash_prepare_draft_ids_kernel`, `dflash_pack_verify_ids_kernel`, tham số `d_pos_base`/`d_ctx_len`/`d_anchor_ptr` trên device (`src/dflash_kernels.hpp`), `DFlashDrafter::draft_block_async` với HIP Graph `graphs_[3][3]` theo `(block_size ∈ {4,8,16}, splits ∈ {1,8,16})` (`slot.full` cho untimed, `slot.fwd`+`slot.sel` quanh `enqueue_draft_head` cho timed), và `forward_chunk(..., ids_on_device, device_m)` cùng deferred timing events để chỉ giữ 1 `hipStreamSynchronize`/chu kỳ (`src/engine.hpp`). Kiểm chứng pass toàn bộ: `cmake --build` sạch zero warning, `check-isa.sh` 10/10 Wave64 zero spill (`muse_run`: 132 kernel), `ctest` 16/16 (gồm unit test `dflash_attn_splits`), Python `unittest` 124 OK (`skipped=5`), `--test-dflash` short fixed (`block16=133,92`, `block8=114,01`, `block4=64,62 tok/s`) và adaptive (`block16=133,67`, `block8=114,26`, `block4=64,83 tok/s`) đều `dflash_parity_ok=true`, `drafter_graph_captures=8`, `drafter_graph_replays=50`, `ring_wrap_2048_exact=true`, `forced_cases_exact=true`; untimed `slot.full` khớp tuyệt đối standalone; `tools.check_dflash_trace` `TRACE PARITY PASS` exact drafts (`block16` `9,87e-3`, `block8` `8,99e-3`); `--bench-dflash` adaptive `pos=508` (`cycle_p50` `83,09→82,91` / `57,55→57,35 ms`) và `pos=2044` (`94,80→94,65` / `63,47→63,31 ms`) đều `greedy_exact_match=true`. `bench_baselines.py --suite dflash` (`greedy_exact_match=true` tất cả): giảm nhẹ overhead `~0,1–0,2 ms/chu kỳ` (fixed `vi` `dflash_8` `57,16→56,95 ms` / `55,82 tok/s`, `en` `dflash_8` `57,05→56,86 ms` / `53,10 tok/s`, `py` `dflash_16` `89,81 tok/s` = `2,04×`; adaptive `en` `dflash_8` `55,77→55,73 ms` / `58,40 tok/s` = `1,32×`, `vi` `dflash_16` `79,57→79,40 ms`, `py` `dflash_16` `89,59 tok/s` = `2,04×`, `dflash_8` `89,28 tok/s` = `2,03×`). Mở khóa `P10-04` (điều khiển block động EMA `16 → 8 → 4 → bypass`) và `P10-05` (`--serve`). Lưu ý: mọi kiểm tra kỹ thuật và parity của `P10-03` đã PASS 100%; giữ mục thứ 3 mở để tuân thủ ràng buộc DAG của `tools.progress` cho đến khi `P10-01` và `P10-02` đóng ngưỡng số liệu.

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
