# T07 — K05 GEMV Wave64

TODO · Chính · Phụ thuộc [T06](T06-dot.md)

## Thực hiện

Dùng GEMV native cho toàn bộ projection thật kể cả output. So từng shape với T03. Đo Gate/Up và Down trên các stack qua T02. Ghi dự toán 52 lần trước khi thử DPP, unroll và số hàng/wave. Chuyển mẫu FFN đã kiểm cho T20a. Từ chối shape ngoài hợp đồng.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] Kiểm toàn bộ shape, biên alignment, báo sai số, GB/s, spill và ngân sách 52 FFN.
- [ ] Lưu lệnh, manifest, log và kết quả T07 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
