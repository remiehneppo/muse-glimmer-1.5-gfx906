# P17 · Tối ưu prefill và decode context dài trên MI50

[Kết quả đo P17](results/mi50-p17.md) · [Checklist triển khai](tickets/P17-long-context.md) · [Bảng tiến độ](tickets/README.md) · [Kết quả P16](results/mi50-p16.md) · [Dữ liệu nền](results/mi50-p16.json)

**[Nghiệm thu P17-07](results/mi50-p17.md#nghiệm-thu-p17-07).** Giữ mặc định cũ. DFlash vẫn là tùy chọn vì TTFT trên tác vụ ngắn tăng hơn 2%. Khi chạy DFlash qua `--serve` không lưu cache phiên, assistant bỏ qua các chunk chắc chắn bị ghi đè trước draft đầu tiên. Target vẫn nạp toàn bộ prompt. [Lệnh tái lập](BUILD.md#nghiệm-thu-p17-07).

**Cập nhật thực nghiệm.** [Shift 9 compact chưa đạt kiểm định tiếng Việt](results/mi50-p17.md#chất-lượng-tiếng-việt). Giữ shift 8 khi chạy adaptive. Các lệnh so shift 9 chỉ phục vụ đo đối chứng. [Hiệu chỉnh sparse 32K](results/mi50-p17.md#sai-số-theo-layer) chưa tìm được layer đạt ngưỡng L2 thử nghiệm. Giữ dense sau khi [sparse adaptive trượt holdout Python](results/mi50-p17.md#holdout-python).

**Cập nhật GEMM.** [Fusion Gate/Up và SwiGLU](results/mi50-p17.md#fusion-gateup-và-swiglu) giảm TTFT 0,65–0,76% ở hai độ dài ngắn. Cờ `--fuse-gate-up` chỉ dùng thử với adaptive. [Needle 20K](results/mi50-p17.md#needle-20k) đạt 3/3 nhưng chưa đủ điều kiện ghép sparse vào Turbo.

## Mốc đo và mục tiêu

Đơn vị tok/s. Cột P17 là mục tiêu nghiên cứu. Số decode P16 tại 128K và 256K dùng KV tổng hợp, ba vòng ABBA. Hai mốc dài hơn mới có một cặp đo. Mốc 32K là số đo nạp đủ prompt của P16 adaptive trong [báo cáo nền](results/mi50-p17.md#nền-p16).

| Context | Decode tham chiếu | Decode dense P17 | Prefill dense P17 | Prefill sparse P17 |
|---|---:|---:|---:|---:|
| 32K | 39,80 | 41–42 | 470–500 | 500–530 |
| 128K | 34,41 | 36–38 | 330–370 | 450–500 |
| 256K | 29,04 | 31–33 | ≥250 | 400–470 |
| 512K | 22,08 | 24–27 | Đo nền | Cần mở rộng capacity |
| Gần 1M | 16,12 | 18–21 | Đo nền | Cần mở rộng capacity |

P16 giảm thời gian kernel Global prefill 128K khoảng 2,8% và decode M=1 khoảng 15,7%. Xem [số đo nạp đủ prompt 128K và 256K](results/mi50-p17.md#nền-p16) trên cùng cấu hình. Không suy ra TTFT từ một chunk cuối.

## Thứ tự thử nghiệm

1. **P17-00 và P17-01 · Đo nền và Split-K.** So sánh shift 8 với 9 trên cùng prompt. P16 đo 449,12 → 419,84 µs ở 128K và 3.159,91 → 2.729,35 µs gần 1M cho Global M=1. Profile riêng partial, reduction 512 segment và workgroup trống tại biên lũy thừa hai. Nhắm tăng 3–8% decode ở context rất dài. Chốt lịch cho cả phiên, đồng nhất target và verify. Kiểm tra định danh prefix và khóa HIP Graph trước khi thử dispatch theo workload.
2. **P17-02 · Dense FA2.** Trong `src/prefill_attention.hpp`, đo riêng ba hướng gồm giao query cho từng Wave64 để giảm barrier, giữ nhiều query trong VGPR để dùng lại K/V, và lưu Q4 packed trong LDS rồi giải mã khi dùng. So sánh DPP, shuffle, `v_perm_b32`, `ds_read_b128`, `ds_write_b128` và xen kẽ VMEM/LDS/VALU với `v_dot2_f32_f16`. Đo số lệnh, bank conflict, VGPR, occupancy và latency. Tách thử nghiệm packed FP16 có đổi làm tròn. Mục tiêu giảm 15–30% thời gian Global prefill. Tránh lặp lại prefetch toàn tile và softmax nhóm 4/8 đã thua ở P15/P16.
3. **P17-03 · Sparse thích ứng.** So từng layer Global với dense, giữ dense ở layer nhạy cảm. Thử K=128/192/256/256 cho 32K/64K/128K/256K, dense tới 16K. Mỗi block có 64 key. Luôn giữ sink, cửa sổ gần nhất và chunk hiện tại. So nhóm 1/2 hàng với 4 hàng, tối ưu top-K trên Wave64. Hiệu chỉnh ngưỡng fallback dense theo độ tập trung điểm trên tập riêng rồi khóa trước holdout. Chỉ nghiên cứu sparse decode sau khi prefill đạt chất lượng.
4. **P17-04 · GEMM.** Ưu tiên Gate/Up và Down. So register tile 4×4, 4×8, 8×4, lịch tải metadata xen kẽ `v_dot4_i32_i8`, dùng lại activation và fusion epilogue với activation/A8. Đối chứng 64×64 XOR-swizzle 84 VGPR trên trọng số repack thực. Mục tiêu tăng 5–10%. P16 đã thấy spill khi ép 64 VGPR.
5. **P17-05 và P17-06 · Speculation và cache.** Chọn block 4/8/16 theo ms/token phát, tính cả calibration, draft, verify, rollback và commit. Bypass sớm khi acceptance thấp. Nhắm 40–50 tok/s tại 128K trên workload phù hợp. Đo tách cold, append, sửa đuôi, đổi phiên và restore. So chi phí tính lại suffix với copy RAM → HBM2. Thử checkpoint, radix matching, giữ phiên nóng trong VRAM và phục hồi bất đồng bộ theo ADR-0002.
6. **P17-07 · Tích hợp.** Đánh giá hai cấu hình dự kiến. Dense Quality ưu tiên chất lượng. Long Context Turbo chỉ ghép sparse, Split-K và speculation đã qua kiểm định riêng và chung. Đây là tên đề xuất, chưa có cờ CLI tương ứng. Giữ cấu hình hiện hành nếu ứng viên không đạt.

Phân bổ công sức dự kiến gồm 40% dense attention và Split-K, 30% sparse, 15% speculation, 10% GEMM và 5% gateway/cache.

## Cách đo và tiêu chí chấp nhận

Chạy tuần tự trên một MI50 32 GiB, power cap 178 W. Giữ Meta QAT, SHA-256, layout, grouped W4A8, Global Q4, assistant W4A16/BF16 và LoRA tắt. Giữ thứ tự FP32 của lịch fixed. Mọi thay đổi số học nằm sau `--adaptive-split-k`. Dùng chunk 512, giữ nguyên tokenizer và ID giữa hai bản.

Ví dụ đo nền từ thư mục gốc với binary P16 đã build. Chuẩn bị `.local/p17/prompt.json` là mảng ít nhất 262.144 ID văn bản thật, không lặp.

```bash
unset HSA_OVERRIDE_GFX_VERSION
mkdir -p .local/p17
.venv/bin/python -m tools.p17_prompt
cp -n build-native-hip/muse-run .local/p17/muse-run-p16
sha256sum .local/p17/muse-run-p16 .local/p17/prompt.json
.venv/bin/python -m tools.bench_longctx --binary .local/p17/muse-run-p16 \
  --lengths 32768 131072 262144 --runs 2 --tokens 129 --chunk 512 \
  --schedule adaptive --ids .local/p17/prompt.json --out .local/p17/base.json
build-native-hip/muse-attn --bench-schedules
```

- Đo fixed và adaptive riêng. Khi so hai binary cùng flags, thêm `--base .local/p17/muse-run-p16` và dùng binary ứng viên với `--runs 6`. So shift 8/9 bằng các lượt xen kẽ với cờ riêng từng lượt. Ghi p50/p95, VRAM, W, tok/J, thời gian tác vụ, SHA-256 và cờ chạy. Dưới 1% cần ít nhất 10 cặp. Không chấp nhận hồi quy trên 2% ở context ngắn.
- Sparse hiện giới hạn tổng capacity 262.144. Với 129 token đầu ra, dùng prompt tối đa 262.015 token cho cả hai nhánh so sánh. Mốc 1M cũng phải chừa chỗ cho đầu ra.
- Kiểm tra riêng từng tập tiếng Việt, C++, Python, hội thoại và tool calling. Yêu cầu KL trung bình ≤0,05, |ΔPPL| ≤2%, top-1 ≥99%, needle recall 100% từ 8K tới 256K ở độ sâu 0,1/0,5/0,9. Kiểm tra causal, ring wrap, rollback, restore và greedy khớp từng token với target cùng lịch.
- Chạy build HIP, CTest, Python unittest, trace fixed 52 layer so P16 và fixture CPU, `--check-invariant`, `--check-sparse`, `--test-dflash` và ISA Wave64 zero spill. Ghi riêng sai lệch CPU có sẵn ở P16. Kiểm tra các ngưỡng 64/84/128 VGPR.
- Ghi kết quả và lý do giữ hoặc loại từng biến thể vào `docs/results/mi50-p17.md` khi có phép đo đầu tiên. Chỉ đánh dấu bước đã kiểm có dòng bằng chứng trong checklist. Cập nhật bảng bằng `.venv/bin/python -m tools.progress --write` rồi chạy `.venv/bin/python -m tools.progress --check`.
