# T09 — K07 Embedding và norm

ACTIVE · Chính · Phụ thuộc [T04](T04-q4k.md)

## Thực hiện

Gather hàng 3744 B, giải mã rồi RMS không scale. Với residual dùng một nhóm 256 thread cho 6656 phần tử, reduce FP32 qua LDS, post norm rồi cộng và pre norm.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] Đối chiếu riêng từng đầu ra, zero và vector cực nhỏ với cả hai epsilon.
- [ ] Lưu lệnh, manifest, log và kết quả T09 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
