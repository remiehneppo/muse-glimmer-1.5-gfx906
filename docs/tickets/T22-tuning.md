# T22 — Chốt cấu hình và holdout

TODO · Chính · Phụ thuộc [T20](T20-prefill.md), [T21](T21-long-context.md)

## Thực hiện

1. Trước khi mở holdout, khóa manifest từ kết quả tuning T16/T18/T20/T21 theo [quy trình T22](../BENCHMARK.md#release). Ghi quyết định repack theo vai trò, thời gian hòa vốn, peak, các chế độ được giữ và [precision từng projection](../adr/0002-q4k-w4a8.md).
2. Xác minh gói offline và đo hai phiên độc lập trên holdout. Kiểm sai số kết hợp so với chuẩn dequant FP32, toàn bộ đường KV FP16 P1 và từng chế độ đã khóa. Ghi rõ depth đã nghiệm thu.
3. Nếu phải sửa ứng viên sau khi xem holdout, dùng tập xác nhận mới. Ghi lý do giữ/bỏ từng tối ưu và căn cứ mở T25–T27.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] Khóa manifest trước holdout. Kiểm hai phiên, precision từng projection, sai số tổng, TTFT, tg128, peak, P1 và các chế độ được giữ.
- [ ] Lưu lệnh, manifest, log và kết quả T22 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
