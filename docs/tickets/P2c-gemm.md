# P2c · Small-M và prefill

[Bảng tiến độ](README.md) · [Kiến trúc](../ARCHITECTURE.md) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Chốt dispatch và phiên bản file target sau khi kiểm đủ M=1/2/4/8/15/16/17/32/64 cùng chunk lẻ.

## P2c-01

**Chuẩn projection nhiều token**

Phụ thuộc: P2a-05, P2b-03

- [x] Nhận A8 [M,K], scale riêng từng hàng và tổng [M,K/256]. Trả output [M,N].
- [x] So với M lần GEMV trên hàng zero xen hàng cực trị và token có scale khác nhau.
- [x] Kiểm M lẻ, stride, biên tile bằng vùng canh và lưu mốc cho năm shape.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [gemm.hpp](../../src/gemm.hpp), [gemm-test](../../tests/gemm.cpp) (pass CTest) và [muse-gemm](../results/p2c-gemm-mi50.jsonl) kiểm `gemm_ref` khớp M× GEMV trên M=1/2/4/8/15/16/17/32/64, hàng zero/cực trị, stride khác chuẩn và vùng canh trên 5 shape.

## P2c-02

**Small-M**

Phụ thuộc: P2c-01

- [x] Tái sử dụng tile trọng số cho M=2–16. So activation trong cache và LDS.
- [x] So output từng token, kiểm không đọc hàng padding ở M=15 và dispatch M=17.
- [x] Đo thời gian cả batch, mỗi token, VGPR và spill, gồm đường verify 8/16.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [muse-gemm](../results/p2c-gemm-mi50.jsonl) kiểm `small_m{2,4,8,16}_{cache,lds}` khớp từng bit với `gemm_ref`, không đọc hàng poisoned ở M=15/17, 0 spill. `small_m8_lds` (30 VGPR, 2 KiB LDS) vượt cache và đạt 2,11× trên `qkvg` M=16 (46,66 µs/tok) và 2,18× trên `gate_up` M=16.

## P2c-03

**GEMM prefill**

Phụ thuộc: P2c-01

- [x] Thử tile 32×64, 64×64, 64×128 với pipeline nạp tile K theo nhóm 256.
- [x] So chuẩn ở biên M và N, kiểm tile thiếu và nhiều chunk liên tiếp.
- [x] Ghi TOPS logic, LDS, thời gian prefill gồm A8 và sai số cho cả năm shape.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [gemm_prefill](../results/p2c-gemm-mi50.jsonl) v2 (K_STEP=64, `uint4` global load, `ds_read_b128` LDS double-buffer) khớp từng bit với `gemm_ref<Grouped>`, 0 spill cho `16×64` (82 VGPR, 11.264 B LDS), `32×64` (83 VGPR, 13.312 B LDS), `64×64` (82 VGPR, 17.408 B LDS) và `128×64` (122 VGPR, 25.600 B LDS). Đạt **24,35 TOPS** trên `gate_up` M=128 (23,15 TOPS ở M=64), **24,52 TOPS** trên `head` M=128, **21,43 TOPS** trên `qkvg` M=128 và **18,75 TOPS** trên `down` M=128.

## P2c-04

**Ngưỡng dispatch**

Phụ thuộc: P2c-02, P2c-03, P2b-07

- [x] Đưa small-M và GEMM vào autotuner. Đo chồng lấn với GEMV ở hai phía ngưỡng.
- [x] Kiểm fallback khi M chưa có profile, chunk cuối ngắn, layout không khớp và profile cũ.
- [x] Lưu kernel và ngưỡng theo shape, xác nhận bằng lượt chạy độc lập.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [dispatch_gemm.hpp](../../src/dispatch_gemm.hpp) và [p2c-format-lock.json](../results/p2c-format-lock.json) chốt ngưỡng `Grouped`: M=1 `GemvTuned`, M=2 `SmallM2Lds`, M=3–4 `SmallM4Lds`, M=5–7 `SmallM8Lds`, M=8–16 `Prefill16x64`, M=17–32 `Prefill32x64`, M>=33 `Prefill64x64`; các nhánh BF16 dùng `SmallM` cho mọi M>=2 và fallback `gemm_ref` khi sai shape. [gemm-test](../../tests/gemm.cpp) và [p2c-prefill-opt-mi50.json](../results/p2c-prefill-opt-mi50.json) xác nhận prefill `grouped` đạt **341,6–349,1 tok/s** ở M=128–256 (`chunk=128`).

## P2c-05

**Khóa định dạng target**

Phụ thuộc: P2c-04

- [x] Chọn layout theo chi phí nạp, VRAM, độ trễ và ngân sách context, ghi version và schema.
- [x] Tạo lại file từ ba shard và đảo toàn bộ về bit gốc. Kiểm loader từ chối version sai.
- [x] Nạp lại bằng profile mới và đường dự phòng. So lại chuẩn projection và lưu hash artifact.

Bằng chứng: 26/12/2026 · [p2c-format-lock.json](../results/p2c-format-lock.json) khóa định dạng `v1`, `layout_id=1` (`mi50-v1` giữ nguyên 1 bản sao), `bytes=14364768256`, SHA-256 `a0b9e71f3ab22bca27b0e0e0862c103d7663ab1eaf756b90c488cc4ca4f77d5e`. `tools.convert --verify-only` đảo toàn bộ 418 ma trận & 209 norm về nguồn QAT; [container.hpp](../../src/container.hpp) và [container-test](../../tests/container.cpp) kiểm từ chối version=2, sai magic, sai revision, lỗi SHA-256 và file cắt ngắn.
