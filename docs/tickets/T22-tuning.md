# T22 — Chốt cấu hình và holdout

TODO · Chính · Phụ thuộc [T20](T20-prefill.md), [T21](T21-long-context.md)

## Thực hiện

Xác minh gói offline độc lập lần cuối. Đo T16/T18/T20/T21 trên holdout. Kiểm cả sai số tích lũy W4A8 + KV so với mốc FP32 trên tập cố định. Chốt cấu hình theo workload, xác nhận có thể chạy lại bản native FP16 và lưu lý do giữ/bỏ từng tối ưu.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] Gói độc lập qua hai phiên, kiểm holdout, sai số tổng, TTFT, tg128, peak và rollback KV FP16.
- [ ] Lưu lệnh, manifest, log và kết quả T22 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
