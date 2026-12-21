# T11 — K10 Local GQA

ACTIVE · Chính · Phụ thuộc [T10](T10-qkvg.md)

[Tiến độ ngoại tuyến ngày 21/12/2026](../VERIFICATION_CHECKLIST.md#group-host) · Chưa nghiệm thu toàn ticket.

## Thực hiện

Dùng chung phép tích lũy FP32 với K11. Ghi trước chunk, đọc tối đa hai dải theo R, chỉ xét 2048 key hợp lệ gần nhất mỗi query. Mốc đầu FP16 trực tiếp không chia đoạn. Đo thêm g=2,S=4 và g=4,S=8 khi đã có merge, tính cả chi phí merge.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] Khớp attention CPU ở 2047,2048,2049,4097. Thử R−1,R,R+1,2R, chunk cắt biên và mask chặn slot cũ hoặc tương lai.
- [ ] Lưu lệnh, manifest, log và kết quả T11 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
