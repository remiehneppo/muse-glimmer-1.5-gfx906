# T08 — K06 · Layout Wave64 trước GEMV và GEMM

ACTIVE · Chính · Phụ thuộc [T06](T06-dot.md)

**21/12/2026** — [Kiểm CPU](../VERIFICATION_CHECKLIST.md#layout-host) loại 160 B vì vượt ngưỡng khi làm tròn α, β. Giữ 192 B trong benchmark và 144 B gốc trong engine. Chờ số đo MI50.

## Thực hiện

1. Dùng mẫu T03, không phụ thuộc loader T16. Dựng mốc 144 B gốc, 144 B tách vùng và 148 B theo [K06](../KERNEL_SPEC.md). So hàng kề với cặp Gate/Up. Kiểm cả hai chiều K=6656 và 19968, K=4096 cho Wo.
2. Kiểm offset 64 bit, căn chỉnh từng vùng, biên hàng, nibble cao/thấp, hai nửa wave, nhóm 32, hệ số 0/63, mã âm và triệt tiêu. Dùng mẫu thật và tổng hợp. Thử các hệ số gộp 160/192 B trên cùng mẫu, ghi sai số và byte riêng.
3. Bàn giao layout và mẫu cho T07/T20a theo [ma trận A/B](../BENCHMARK.md#layout-ab). T08 chỉ xác nhận dữ liệu và ánh xạ. Chọn ứng viên sau cả hai phép đo. T16 nạp model theo layout ứng viên. T20b và T21 chọn cấu hình trên tập tuning trước khi T22 xác nhận độc lập.

## Nghiệm thu

- [ ] Khôi phục đúng byte Q4_K cho 144/148 B, dot và min khớp T06. Phân loại riêng sai số 160/192 B.
- [ ] Lưu lệnh, manifest, log và kết quả T08 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
