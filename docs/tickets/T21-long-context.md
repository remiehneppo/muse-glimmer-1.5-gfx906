# T21 — K19 · KV Q8_0 và FP16

ACTIVE · Chính · Phụ thuộc [T20](T20-prefill.md)

[Tiến độ ngoại tuyến ngày 21/12/2026](../VERIFICATION_CHECKLIST.md#group-host) · Chưa nghiệm thu toàn ticket.

## Thực hiện

Dùng K19 theo loại layer. So P1 → QG để đo 13 global, rồi QG → Q để đo 39 local. Đo cả M=1 và chunk, kiểm lại Q trực tiếp với P1. Tách chi phí ghi, dequant tile và đọc lặp. Không giải nén cả cache. Đo trên tập tuning, ghi cả kết quả âm. Thiếu tham chiếu KV FP16 ở một depth thì không duyệt QG/Q ở depth đó. Chuyển danh sách ứng viên sang T22 để khóa trước khi mở holdout.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] So P1/QG/Q ở 8K,32K,128K về KV, peak, TTFT, tg128, PPL, top-1 và retrieval đầu/giữa/cuối. Báo riêng tiết kiệm và tốc độ. Thử 512K/1M khi đủ tài nguyên.
- [ ] Lưu lệnh, manifest, log và kết quả T21 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
