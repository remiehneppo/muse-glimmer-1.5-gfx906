# P5 · DFlash-2 tùy chọn

[Bảng tiến độ](README.md) · [Kiến trúc](../ARCHITECTURE.md) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Giữ target chạy độc lập. Chỉ bật drafter khi greedy khớp target và tăng tốc toàn chu kỳ. Sampling speculative cần phép xác minh phân phối riêng.

**Kết quả chốt P5** — Target độc lập giữ nguyên mặc định (`~27,2–29,9 tok/s` `grouped`). DFlash-2 đạt **100% greedy match** trên mọi kiểm thử (`block=16` và `block=8`, rollback biên SWA-2048, EOS, capacity boundary) và giữ tùy chọn qua `--assistant .local/glimmer-assistant.mi50`: tăng tốc mạnh trên code Python (**56,53 tok/s** `block=16` = **2,08×** và **54,31 tok/s** `block=8` = **2,00×** so với `27,15 tok/s`, trung bình `9,07` / `6,35` token/chu kỳ), tiếng Anh `block=8` đạt **27,98 tok/s** nhỉnh hơn `27,64 tok/s` standalone (`3,26` tok/chu kỳ) sau khi sửa lưới `rows_per_blk=64` cho kernel W4A16 `M<=8`, còn tiếng Việt đạt `2,44` tok/chu kỳ (`19,93 tok/s` `block=8` vs `27,83 tok/s`) nên chưa bật mặc định.

## P5-01

**Artifact assistant**

Phụ thuộc: P4-05

- [x] Xác minh revision, hash, trường target, vocab, số lớp và tap với config target.
- [x] Repack riêng 36 ma trận và giữ 45 tensor BF16. Không thay activation hay KV bằng A8.
- [x] Đảo byte và so toàn bộ với nguồn. Từ chối assistant sai target, kiểm vẫn chạy khi không nạp assistant.

Bằng chứng: [tools/assistant.json](../../tools/assistant.json), [tools/fetch_assistant.py](../../tools/fetch_assistant.py), [tools/convert_assistant.py](../../tools/convert_assistant.py), [tests/test_assistant_convert.py](../../tests/test_assistant_convert.py) (`--verify-only` xác nhận 107 section revision `1966a87abdb368b106ae19d1382667ecf6d0b928`, 3/3 unit test từ chối target sai khớp `OK`).

## P5-02

**Projection W4A16**

Phụ thuộc: P5-01

- [x] Xây chuẩn BF16 cho activation × W4, chỉ rõ điểm cast và kiểu tích lũy.
- [x] Viết kernel HIP bảo toàn ngữ nghĩa BF16, không giả định phần cứng hỗ trợ trực tiếp.
- [x] So từng shape với chuẩn và đo độ trễ, tài nguyên và chi phí chuyển kiểu.

Bằng chứng: [src/w4a16_kernels.hpp](../../src/w4a16_kernels.hpp), [src/w4a16.hip.cpp](../../src/w4a16.hip.cpp), [tests/w4a16.cpp](../../tests/w4a16.cpp), [docs/results/p5-w4a16-mi50.json](../results/p5-w4a16-mi50.json) (0 spill, tối đa 80 VGPRs, `rel_l2 < 1e-5` cả 7 shape W4A16 và 2 shape BF16 ở cả `M=16/15` và `M=8/7`; `lm_head M=15 = 8,89 ms`, `M=7 = 4,54 ms`; `gate_up M=16 = 1,78 ms`, `M=8 = 0,97 ms`; `fc M=16 = 1,93 ms`, `M=8 = 1,07 ms`).

## P5-03

**Tap và context buffer**

Phụ thuộc: P5-02

- [x] Lấy hidden states đúng vị trí tap 1/13/25/37/49 và thứ tự tham chiếu.
- [x] Ghép, chiếu và chuẩn hóa context. Chỉ commit trạng thái được chấp nhận.
- [x] So trace từng tap, thử reset, đoạn ngắn và biên SWA. Loại dữ liệu của token bị từ chối.

Bằng chứng: [src/engine.hpp](../../src/engine.hpp) (`dflash_capture_tap_bf16_kernel` sau block `0, 12, 24, 36, 48`), [src/dflash.hpp](../../src/dflash.hpp) (`commit_context` + SWA-2048 BF16 ring), [docs/results/p5-dflash-parity-mi50.json](../results/p5-dflash-parity-mi50.json).

## P5-04

**Dynamic convolution**

Phụ thuộc: P5-03

- [x] Xác minh vị trí và thứ tự convolution hai tap theo tham chiếu assistant.
- [x] Kiểm token đầu, token trước block và trạng thái khi hủy draft.
- [x] So từng đầu ra với chuẩn BF16 ở biên block và sau reset.

Bằng chứng: [src/dflash_kernels.hpp](../../src/dflash_kernels.hpp) (`dflash_conv2_bf16_kernel`), [tools/dflash_ref.py](../../tools/dflash_ref.py), [tests/test_dflash_ref.py](../../tests/test_dflash_ref.py).

## P5-05

**Graph drafter**

Phụ thuộc: P5-04

- [x] Dựng anchor, mask, attention và FFN năm lớp theo config. Dùng đúng mask drafter.
- [x] Kiểm KV BF16, cửa sổ, LM head và quy tắc logits riêng của assistant.
- [x] So trace từng lớp và logits block 16 trước khi thử block 8.

Bằng chứng: [tools/check_dflash_trace.py](../../tools/check_dflash_trace.py), [docs/results/p5-dflash-parity-mi50.json](../results/p5-dflash-parity-mi50.json) (`embed rel_l2=0`, `logits rel_l2=2,66e-3` ở `block=16` và `1,67e-3` ở `block=8`, dự đoán draft khớp 100% ở cả hai block).

## P5-06

**Chọn ứng viên**

Phụ thuộc: P5-05

- [x] Trích top-16 theo vị trí. Đối chiếu codebook, projection và hàm chấm điểm với chuẩn Meta.
- [x] Kiểm chỉ số token, hòa điểm và đường đi bằng vét cạn trên ví dụ nhỏ.
- [x] So cả chuỗi đề xuất, latency selector và bộ nhớ tạm cho block 16/8.

Bằng chứng: [tests/test_dflash_ref.py](../../tests/test_dflash_ref.py), [tests/dflash.cpp](../../tests/dflash.cpp), [src/dflash_kernels.hpp](../../src/dflash_kernels.hpp) (`dflash_topk_stage1_kernel` + `dflash_topk_merge_and_select_kernel`), [docs/results/p5-dflash-bench-mi50.json](../results/p5-dflash-bench-mi50.json) (`draft_selector_ms` ~`1,1 ms`/chu kỳ ở `block=16`, ~`0,65 ms`/chu kỳ ở `block=8`).

## P5-07

**Verify và rollback**

Phụ thuộc: P5-06

- [x] Target trả đủ logits verify. Tách KV tạm với phần đã commit, gồm cả tap và trạng thái conv.
- [x] Thử từ chối ngay, ở giữa, nhận hết, EOS, hết context và rollback qua biên ring.
- [x] So từng ID greedy và KV sau bước tiếp theo với target độc lập. Không bật sampling speculative khi chưa kiểm phân phối.

Bằng chứng: [src/prefix.hpp](../../src/prefix.hpp) (`rollback`), [src/engine.hpp](../../src/engine.hpp) (`generate_tokens_dflash` + `dflash_backup/restore_swa_slots_kernel`), [src/muse_run.hip.cpp](../../src/muse_run.hip.cpp) (`--test-dflash`), [docs/results/p5-dflash-parity-mi50.json](../results/p5-dflash-parity-mi50.json).

## P5-08

**Đo lợi ích DFlash-2**

Phụ thuộc: P5-07

- [x] Giữ cùng prompt, KV, prefix và giới hạn sinh. Đo target đơn và block 16/8.
- [x] Ghi số đề xuất, tỷ lệ nhận, số token xuất mỗi chu kỳ, chi phí draft, selector, head, verify và rollback.
- [x] So tok/s, p50/p95, peak VRAM và khớp greedy trên holdout. Giữ target đơn nếu không đạt.

Bằng chứng: [docs/results/p5-dflash-bench-mi50.json](../results/p5-dflash-bench-mi50.json) (đo bằng `muse-run --bench-dflash --max-tokens 128` với `Prefill8x*`/`Prefill16x*` trong [src/dispatch_gemm.hpp](../../src/dispatch_gemm.hpp) và sửa `rows_per_blk=64` trong [src/w4a16_kernels.hpp](../../src/w4a16_kernels.hpp): Python code **56,53 tok/s** `block=16` và **54,31 tok/s** `block=8` vs `27,15 tok/s` standalone; EN `block=8` **27,98** vs `27,64 tok/s`; VI `block=8` `19,93` vs `27,83 tok/s`; peak VRAM `15.922 MiB` với assistant so với `14.152 MiB` khi chạy target đơn 8K).
