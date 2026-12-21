# T10 — K08 và K09 Chuẩn bị attention

ACTIVE · Chính · Phụ thuộc [T07](T07-gemv.md), [T09](T09-norm.md)

## Thực hiện

Q,K,V,G dùng bốn con trỏ riêng, cùng input 6656, tổng đầu ra 8704. Một wave/head xử lý hai phần tử/lane. Norm Q/K, local xoay cặp kề theo bảng sin/cos FP32 dùng chung. Global bỏ RoPE. Ghi K,V trực tiếp theo [ring và mask](../ARCHITECTURE.md).

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] So Q,K,V,G và slot cache tại 0,2047,2048 cho block 0 và 3. Kiểm scale chỉ áp dụng một lần và RoPE local tại 131071,1048575 bằng mẫu rời.
- [ ] Lưu lệnh, manifest, log và kết quả T10 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
