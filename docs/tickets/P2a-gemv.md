# P2a · Microbenchmark và GEMV

[Bảng tiến độ](README.md) · [Kiến trúc](../ARCHITECTURE.md) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Có kernel đúng trên MI50 cho M=1 và mốc so sánh cho cả năm shape. Với mỗi kernel HIP, lưu lệnh, ISA, sai số và thời gian theo [quy trình đo](../IMPLEMENTATION_PLAN.md).

## P2a-01

**Bộ đo muse-bench**

Phụ thuộc: P0-04

- [x] Tách warm-up, correctness và vòng đo bằng HIP events trên cùng stream. Đo wall clock riêng cho toàn bước.
- [x] Xuất JSON gồm revision, thiết bị, flags, seed, shape, layout, số lần, p50/p95 và tài nguyên kernel.
- [x] Dùng log giả lập kiểm sai kết quả, thiếu mốc, mốc khác stack và hồi quy vượt ngưỡng. Không xếp hạng kernel sai.

Bằng chứng: 26/12/2026 · MI50 32 GiB, ROCm `7.14.60850-1b2a555677` · [base](../results/p2a-gemv-mi50-base.jsonl) và [cand](../results/p2a-gemv-mi50-cand.jsonl) chạy `muse-bench .local/gemv-v1/*.bin` (6 warm-up, 60 repeats xen kẽ, 15 tổ hợp). `tools.bench_compare` trả `ok: true` với cùng stack/revision/seed. [bench_stats](../../tests/bench_stats.cpp) và [test_bench_compare](https://github.com/remiehneppo/muse-glimmer-1.5-gfx906/blob/4c130509bffd46514f35d716aceb2a7eff9221cf/tests/test_bench_compare.py) pass CTest.

## P2a-02

**Mốc phần cứng**

Phụ thuộc: P0-05, P2a-01

- [x] Chạy dot4, đọc HBM, copy và launch rỗng lặp lại cùng điều kiện với probe.
- [x] Đối chiếu checksum và công thức byte đọc/ghi, ghi xung, nhiệt độ và độ dao động.
- [x] Lưu mốc theo stack. Xác nhận hai lần chạy cùng cấu hình cho báo cáo so sánh được.

Bằng chứng: 26/12/2026 · MI50 32 GiB, ROCm `7.14.60850-1b2a555677`, nhiệt độ edge 25–28 °C / junction 27–29 °C / memory 29–30 °C, sclk 925 MHz, mclk 350 MHz (idle), 23 W · [Hai lượt probe](../results/p0-probe-mi50.txt) qua checksum đọc HBM 1 GiB: `read_GB_s` 770,50–770,78 GB/s (<0,04%), `copy_GB_s` 762,73–795,08 GB/s, `empty_us` 1,454–1,458 µs, `dot4_us` 5,418–5,470 µs, `dot2_us` 4,904–5,029 µs.

## P2a-03

**Unpack trên GPU**

Phụ thuộc: P1-05, P2a-02

- [x] Tách mỗi dword thành hai nhóm bốn byte cho dot4, thử load 64/128 bit đúng căn chỉnh.
- [x] So mọi mã với CPU trên byte 0x00–0xff, hàng cuối và biên tile. Đặt vùng canh trước/sau output.
- [x] Kiểm vùng canh nguyên vẹn và đo GB/s theo byte layout thực, báo riêng chi phí ghi output.

Bằng chứng: 26/12/2026 · MI50 32 GiB, ROCm `7.14.60850-1b2a555677` · [muse-unpack](../results/p2a-unpack-mi50.jsonl) kiểm 188.835.840 mã và vùng canh 128 B ở cả ba kích thước K=4096/6656/19968 (N=2049), mã thoát 0. Đọc 64-bit (`global_load_dwordx2`) nhanh nhất: K=4096 đạt 566,06 GB/s (22,24 µs vs store_only 29,60 µs), K=6656 đạt 645,75 GB/s (31,68 µs vs 42,88 µs), K=19968 đạt 759,55 GB/s (80,80 µs vs 96,80 µs).

## P2a-04

**RMSNorm và A8**

Phụ thuộc: P1-03, P2a-02

- [x] Viết đường tách norm, amax, RTNE và tổng INT32 rồi thử fusion.
- [x] Kiểm reduction nhiều wave với cực trị ở wave cuối, input zero, tie, clipping và K=4096/6656/19968.
- [x] So norm với chuẩn FP32, so chính xác scale, mã và tổng trên cùng input sau norm. Đo cả hai đường.

Bằng chứng: 26/12/2026 · MI50 32 GiB, ROCm `7.14.60850-1b2a555677` · [muse-norm](../results/p2a-norm-mi50.jsonl) qua 484 ca (15 tổng hợp + 469 trace Meta `vi`/`code`/`tool`), `scale_changed=0`, `codes_changed=0`, `sums_changed=0`. Đường gộp nhanh hơn đường tách ở cả ba K: K=4096 p50 30,08 vs 35,04 µs; K=6656 p50 43,52 vs 50,88 µs; K=19968 p50 102,32 vs 115,52 µs.

## P2a-05

**GEMV tham chiếu**

Phụ thuộc: P1-04, P2a-03, P2a-04

- [x] Nhận W4 [N,K/2], metadata [N,K/256], A8 [K], sx và tổng nhóm. Trả FP32 [N].
- [x] Kiểm từng dot INT32 và offset phân số, scale đổi giữa nhóm, toàn số âm và chuẩn bằng 0.
- [x] So CPU trên QKVG, O, gate/up, down, head. Ghi L2 tương đối và lỗi tuyệt đối cực đại trước khi đo mốc.

Bằng chứng: 26/12/2026 · MI50 32 GiB, revision `a40eef9` · [Tradeoff MI50](../results/p2a-gemv-mi50-tradeoff.txt) và [cand](../results/p2a-gemv-mi50-cand.jsonl) kiểm `audit_dots` 7.143.552 dot INT32 trên GPU và khớp bit `bf16_lut` với `meta` (`meta_rel_l2` 2,11e-8–3,18e-8). Thời gian p50 (`meta` / `bf16_lut` / `grouped`): `o` 80,96 / 82,40 / 70,08 µs (1,16×); `qkvg` 145,59 / 125,60 / 86,72 µs (1,68×); `down` 334,79 / 294,39 / 182,79 µs (1,83×); `gate_up` 676,94 / 550,78 / 347,27 µs (1,95×); `head` 3320,92 / 2732,06 / 1677,62 µs (1,98×). Sai số `grouped` so với Meta 0,143–0,166%.

## P2a-06

**GEMV Wave64**

Phụ thuộc: P2a-05

- [x] Chuyên biệt M=1 cho năm shape. Thử 8/16/32/64 lane mỗi hàng và load 64/128 bit.
- [x] Kiểm v_dot4_i32_i8, biên output, VGPR, SGPR, scratch và không cấp phát trong đường launch.
- [x] So với GEMV tham chiếu trên cùng A8, báo thời gian từng shape và cả chi phí lượng tử.

Bằng chứng: 26/12/2026 · MI50 32 GiB, ROCm `7.14.60850-1b2a555677` · [So số lane MI50](../results/p2a-lanes-mi50.jsonl) qua kiểm vùng canh và khớp chính xác grouped CPU trên cả 20 tổ hợp (5 shape × 4 cấu hình), 0 spill. Cấu hình nhanh nhất mỗi shape: `qkvg` 8 lane/128b = 53,60 µs (2,72× vs Meta); `o` 64 lane/32b = 48,16 µs (1,68×); `gate_up` 8 lane/128b = 219,35 µs (3,09×); `down` 16 lane/64b = 119,04 µs (2,81×); `head` 8 lane/128b = 1130,92 µs (2,94×). Chi phí chuẩn bị A8 gộp đo riêng ở P2a-04: 30,1–102,3 µs.

## P2a-07

**Reduction theo nhóm hoặc cuối hàng**

Phụ thuộc: P2a-06

- [x] Viết hai biến thể theo kiến trúc. Chỉ một lane cộng offset × tổng cho mỗi nhóm khi dồn cuối hàng.
- [x] Kiểm dot cục bộ, S bằng 0 và khác 0, scale xen kẽ và 78 nhóm của down.
- [x] Đo sai số tích lũy và latency xen kẽ. Chỉ đưa biến thể đạt ngưỡng đã chốt vào autotuner.

Bằng chứng: 26/12/2026 · MI50 32 GiB, ROCm `7.14.60850-1b2a555677` · [So hai cách cộng MI50](../results/p2a-reductions-mi50.jsonl) kiểm 228.593.664 dot cục bộ trên GPU qua `audit_local`, `delta_rel_l2` lớn nhất 5,21e-7 (`down` 78 nhóm). `grouped_row` (17 VGPR) nhanh hơn `grouped` (19 VGPR) trên cả 5 shape: `down` 169,19 vs 182,39 µs (1,98× vs Meta), `qkvg` 76,80 vs 86,80 µs (1,90×), `o` 64,88 vs 70,88 µs (1,26×), `head` 1517,79 vs 1693,94 µs (2,19×). Cả hai đạt ngưỡng đưa vào autotuner.
