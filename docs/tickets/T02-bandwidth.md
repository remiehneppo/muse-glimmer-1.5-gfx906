# T02 — K01 HBM và ISA

ACTIVE · Chính · Phụ thuộc [T00](T00-environment.md)

## Thực hiện

Đọc tuần tự buffer 1 GiB bằng vector 16 B, checksum từng nhóm. Đo riêng copy, launch rỗng, chuỗi dot2 và dot4 độc lập. Kiểm kết quả với CPU, dùng llvm-objdump xác nhận lệnh và lưu ISA làm mốc cho T07/T20a.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] Checksum khớp CPU, xác nhận dot2/dot4 bằng ISA và CPU, báo GB/s đọc và latency launch.
- [ ] Lưu lệnh, manifest, log và kết quả T02 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
