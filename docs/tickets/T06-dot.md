# T06 — K04 Dot W4A8

ACTIVE · Chính · Phụ thuộc [T04](T04-q4k.md), [T05](T05-q8.md)

## Thực hiện

Kiểm dot4 có dấu, tổng activation INT16 và tích INT32 đến ±60960. Kiểm min đúng một lần mỗi nhóm, không gộp qua biên scale. So CPU khi half(d·sum) khác half(d)·sum.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] INT32 khớp và FP32 qua ngưỡng native, gồm số âm và triệt tiêu.
- [ ] Lưu lệnh, manifest, log và kết quả T06 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
