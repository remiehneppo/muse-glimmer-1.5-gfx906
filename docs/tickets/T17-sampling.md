# T17 — K15 và K16 LM Head

ACTIVE · Chính · Phụ thuộc [T07](T07-gemv.md), [T09](T09-norm.md)

[Kiểm tra trace và K03 trên host](../VERIFICATION_CHECKLIST.md#trace-host) · Chưa chạy trên GPU.

## Thực hiện

RMS cuối, GEMV 6656 → 202048, scale rồi tanh. Reduce argmax theo wave rồi toàn GPU, ưu tiên ID nhỏ khi hòa. Bản đầu chỉ sinh greedy. Cho phép lấy logits để kiểm thử.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] So logits, ID tại tie và softcap bão hòa. Đo latency GPU và chi phí trả ID.
- [ ] Lưu lệnh, manifest, log và kết quả T17 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
