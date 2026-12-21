# T01 — Đối chứng ngoài tùy chọn

TODO · Tùy chọn · Phụ thuộc [T00](T00-environment.md), [T03](T03-fixtures.md)

## Thực hiện

Khảo sát U, F0, F1 theo P0/P1/Q trong [benchmark](../BENCHMARK.md). Ghi placement, K/V dtype, FA thực, rotation, chuyển đổi và fallback. Chỉ so stack trên cùng engine và cùng cấu hình.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] Có pp512, tg128@0 và tg128@8192 cho P0/P1/Q hoặc lý do ca bị chặn. Xác minh FA với V Q8.
- [ ] Lưu lệnh, manifest, log và kết quả T01 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
