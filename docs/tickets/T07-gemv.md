# T07 — K05 GEMV Wave64

ACTIVE · Chính · Phụ thuộc [T08](T08-repack.md)

## Thực hiện

Dùng GEMV native cho toàn bộ projection thật kể cả output. So từng shape với T03. Đo Gate/Up và Down trên các stack qua T02. Giữ một stack cố định khi so M=1 theo [ma trận layout](../BENCHMARK.md#layout-ab). Ghi dự toán 52 lần trước khi thử DPP, unroll và số hàng/wave. Lưu ISA của vòng lặp K, phân tích s_waitcnt, VGPR và spill theo [benchmark](../BENCHMARK.md#schedule-ab). Chuyển mẫu FFN đã kiểm cho T20a. Từ chối shape ngoài hợp đồng.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] Kiểm toàn bộ shape, biên alignment, so M=1 theo layout, báo sai số, GB/s, ISA, VGPR, spill và ngân sách 52 FFN.
- [ ] Lưu lệnh, manifest, log và kết quả T07 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
