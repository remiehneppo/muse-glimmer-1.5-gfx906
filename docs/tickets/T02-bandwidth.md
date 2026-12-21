# T02 — K01 HBM và ISA

TODO · Chính · Phụ thuộc [T00](T00-environment.md)

## Thực hiện

Đọc tuần tự buffer 1 GiB bằng vector 16 B, checksum từng nhóm. Đo riêng copy, launch rỗng, chuỗi dot2 và dot4 độc lập. Kiểm tra llvm-objdump.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] Checksum khớp CPU, xác nhận instruction thực, báo GB/s đọc và latency launch.
- [ ] Lưu lệnh, manifest, log và kết quả T02 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
