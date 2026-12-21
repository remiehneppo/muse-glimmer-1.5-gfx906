# T12 — K11 Global GQA

ACTIVE · Chính · Phụ thuộc [T10](T10-qkvg.md)

[Tiến độ ngoại tuyến ngày 21/12/2026](../VERIFICATION_CHECKLIST.md#group-host) · Chưa nghiệm thu toàn ticket.

## Thực hiện

Dùng cùng attention trên vùng liên tục từ đầu đến query. Với M=1 đo trực tiếp và chia S đoạn không rỗng. So đoạn 2048 với cách chia theo số nhóm của K10. Chỉ ghi partial m,l,o FP32 và merge khi S>1. Giữ causal mask, bỏ tile rỗng và tái sử dụng scratch giữa các layer.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] So với softmax toàn dãy ở 1,2049,8193 token và score lớn. So direct và split, báo scratch, số nhóm và latency gồm merge.
- [ ] Lưu lệnh, manifest, log và kết quả T12 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
