# T23 — K20 Xác minh nhiều token

TODO · Tùy chọn · Phụ thuộc [T22](T22-tuning.md)

## Thực hiện

Đo lookup 4/8 trước. Với DFlash, xác minh SHA [drafter](../RESEARCH.md), tokenizer, target layers, mask, hỗ trợ của đúng commit, logits từng vị trí và peak VRAM. Thử 4/7/15 nếu hỗ trợ, ghi M thực kể cả token đầu. Xác nhận M≤Umax. Bỏ suffix bằng cách chỉ commit độ dài prefix chấp nhận, kiểm slot cũ và forward token sửa đúng một lần. Đo tổng thời gian draft + verify + rollback chia số token sinh hợp lệ, theo tiếng Việt, Anh và code. Báo batch riêng.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] Greedy khớp khi nhận hết, từ chối đầu/giữa, qua biên ring và gặp EOG. Báo acceptance, ms/token, tok/s và peak VRAM.
- [ ] Lưu lệnh, manifest, log và kết quả T23 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
