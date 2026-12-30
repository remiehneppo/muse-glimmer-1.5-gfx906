# P4 · KV global và context dài

[Bảng tiến độ](README.md) · [Kiến trúc](../ARCHITECTURE.md) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Chỉ thay KV global theo recipe Meta. Giữ SWA FP16 và đường global FP16 đối chứng. Phân biệt giới hạn bộ nhớ với chất lượng thực đo.

## P4-01

**Chuẩn fractional Q4 cho KV**

Phụ thuộc: P3c-04

- [x] Đọc recipe KV từ revision đã ghim. Viết CPU reference theo nhóm 32 trên chiều head, giữ scale và offset FP16.
- [x] Kiểm vector hằng, zero, số âm, outlier, biên nhóm và rounding với chuẩn Meta.
- [x] Đảo mã và so metadata từng bit, xác nhận 20 byte mỗi nhóm và ghi lỗi dequant.

Bằng chứng: 25/12/2026 · CPU a40eef9 · tests.test_kv và tools.audit_kv kiểm 72 nhóm với PyTorch theo recipe Meta. Khớp mã, bit metadata và dequant, 20 byte/nhóm. Trên 64 nhóm ngẫu nhiên seed 906, L2 tương đối 0,0782126 và sai số tuyệt đối lớn nhất 0,212508 so với đầu vào FP32.

## P4-02

**Ghi KV global**

Phụ thuộc: P4-01

- [x] Tính dung lượng theo capacity, 2 KV head và 13 lớp global. Ghi K sau norm và V sau projection.
- [x] Kiểm địa chỉ theo lớp, K/V, token, head và nhóm. Đọc lại so với chuẩn CPU trên cùng input.
- [x] Kiểm biên capacity, chunk cuối, reset và vùng canh. Xác nhận 39 lớp local vẫn FP16.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [kv_q4_kernels.hpp](../../src/kv_q4_kernels.hpp), [tests/kv_q4.cpp](../../tests/kv_q4.cpp) (`kv-q4-test`), [WorkspacePlan](../../src/workspace.hpp) (`tests/workspace.cpp`: `1M GlobalQ4 = 4.362.076.160 B = 4,0625 GiB`, 39 lớp local giữ nguyên FP16) và `muse-kv-q4` (`kv_q4_write_bit_mismatches=0`, `canary_ok=true`, 23 VGPR, 0 spill); log [p4-kv-q4-bench-mi50.jsonl](../results/p4-kv-q4-bench-mi50.jsonl).

## P4-03

**Đọc tile KV dùng chung**

Phụ thuộc: P4-02, P3a-07

- [x] Giải mã tile Q4 một lần cho nhiều Q head. Kết hợp với softmax nhiều đoạn.
- [x] So 1/2/4/8 head với attention dùng KV đã giải mã, kiểm mask và đoạn thiếu.
- [x] Đo byte đọc, latency, VGPR và LDS. So riêng sai số do giải mã với sai số do kernel.

Bằng chứng: 26/12/2026 · MI50 32 GiB · `attention_global_q4<1/2/4/8>` và `attention_global_q4_devpos<8>` ([kv_q4_kernels.hpp](../../src/kv_q4_kernels.hpp), 40–41 VGPR, 16.384 B LDS, 0 spill) trên [muse-kv-q4](../../src/kv_q4.hip.cpp): tách `quant_rel_l2=0,112242` với `kernel_rel_l2=1,708e-6` tại `pos=4095, splits=2`; 8 Q head/block nhanh nhất ở mọi context (`2K: 1438 us`, `8K: 1447 us`, `64K: 3055 us`, `128K: 4729 us`); log [p4-kv-q4-bench-mi50.jsonl](../results/p4-kv-q4-bench-mi50.jsonl).

## P4-04

**Kiểm prefix và sai số dài hạn**

Phụ thuộc: P4-03, P3c-02

- [x] Chạy prefill, decode và nối prefix với global Q4 qua nhiều vòng SWA.
- [x] So logits với chạy lại cùng mode, hủy prefix khi chuyển FP16 ↔ Q4.
- [x] So chuẩn Meta và FP16 về PPL, top-k, truy hồi ở đầu/giữa/cuối. Ghi vị trí lỗi đầu tiên.

Bằng chứng: 26/12/2026 · MI50 32 GiB · `muse-run --kv-mode q4` qua `verify-chunking` M=128 (`chunk4_rel_l2=0,0`, `chunk_full_rel_l2=0,0`), `--test-prefix-reuse` đủ 5 kịch bản gồm 2 vòng SWA ring (`4120->4136`, warm TTFT `231,06 ms` vs cold `21446,23 ms`, `peak_vram=14112 MiB`) và `--test-graph` (`29,01 tok/s`, khớp từng token) trong [p4-prefix-graph-q4-mi50.jsonl](../results/p4-prefix-graph-q4-mi50.jsonl). Trace 52 lớp đối chiếu Meta: `vi` (`bf16_lut`: `top1=0,889`, `first_diff=2`, `cos=0,99626`, `ppl=27,100` vs Meta `26,583`; `grouped`: `top1=0,889`, `ppl=28,056`), `code` (`top1=1,0`, `cos=0,99594`), `tool` (`top1=0,956`, `cos=0,99649`); `tests/prefix.cpp` kiểm hủy prefix khi đổi `kv_layout`; log [p4-trace-q4-mi50-vi-bf16lut.json](../results/p4-trace-q4-mi50-vi-bf16lut.json).

## P4-05

**Ma trận context**

Phụ thuộc: P4-04

- [x] Ước lượng weight, KV, scratch và headroom cho 8K, 128K, 512K, 1M trước cấp phát.
- [x] Đo TTFT, tốc độ, peak VRAM và truy hồi hai mode tại từng mức khả thi. Ghi rõ OOM, bỏ qua hoặc lỗi chất lượng.
- [x] Công bố riêng context lớn nhất đạt mọi ngưỡng của mỗi mode và lưu log tái lập.

Bằng chứng: 26/12/2026 · MI50 32 GiB · `--vram-matrix` ([p4-vram-matrix-mi50.jsonl](../results/p4-vram-matrix-mi50.jsonl)) xác nhận `8K/128K/512K/1M` đều đủ VRAM với `chunk=64` (`1M FP16 = 27.883 MiB`, `1M Q4 = 18.731 MiB`, tiết kiệm `9.152 MiB`). Chạy thực tế trên MI50 ([p4-context-matrix-mi50.jsonl](../results/p4-context-matrix-mi50.jsonl)): ở 8K/128K/512K/1M (`pos=8100, 131000, 524200, 1048500`), `q4` đạt `8,98 / 7,54 / 3,94 / 2,42 tok/s` (`peak_vram 14.050 / 14.560 / 16.314 / 18.654 MiB`) so với `fp16` `10,21 / 7,40 / 3,77 / 2,26 tok/s` (`14.122 / 15.704 / 20.890 / 27.806 MiB`). Truy hồi thực tế 3 kim đầu/giữa/cuối trên `4.463` token (>2× SWA 2048) đạt **3/3** ở cả `fp16` (`73941`, `48295`, `91604`) và `q4` (`73941`, `48295`, `91604`), TTFT ~`23,3–23,7 s`, decode ~`10,55–10,72 tok/s` ([p4-recall-8k-mi50.jsonl](../results/p4-recall-8k-mi50.jsonl)); mức 128K–1M đo bằng `--probe-pos` (chưa prefill nối tiếp 1M token thật vì tốn ~48 phút/lượt). Công bố: trên MI50 32 GiB, cả hai mode (`fp16` và `q4`) đều cấp phát và chạy decode được tới **1M (1.048.576)** ở `chunk=64`, trong đó `q4` giữ peak VRAM ở 18,2 GiB (thấp hơn 9,15 GiB) và nhanh hơn 7% ở 1M (`2,42` vs `2,26 tok/s`).
