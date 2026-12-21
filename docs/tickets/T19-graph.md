# T19 — HIP Graph

TODO · Tùy chọn · Phụ thuộc [T18](T18-cli.md)

## Thực hiện

So eager với HIP Graph native, kiểm capture, replay và recapture khi grid đổi. Chỉ quay lại eager trước khi có ghi. Hủy trạng thái dở dang.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] So trace qua rollover và thay đổi số đoạn. Đo launch overhead và p50/p95 trước và sau capture.
- [ ] Lưu lệnh, manifest, log và kết quả T19 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
