# T23 — K20 Xác minh nhiều token

TODO · Tùy chọn · Phụ thuộc [T22](T22-tuning.md)

## Thực hiện

Đo lookup 4/8 trước. Với DFlash, xác minh SHA [drafter](../RESEARCH.md), tokenizer, target layers, mask, hỗ trợ của đúng commit, logits từng vị trí và peak VRAM. Thử 4/7/15 nếu hỗ trợ, ghi M thực kể cả token đầu. Xác nhận M≤Umax. Kiểm draft đầu bằng logits của prefix, token sau bằng hàng liền trước. Bỏ suffix bằng cách chỉ commit độ dài prefix chấp nhận, kiểm slot cũ. ID sửa chỉ forward nếu tiếp tục, đúng một lần trước khi commit KV của nó. Đo tổng thời gian draft + verify + rollback chia số token sinh hợp lệ, theo tiếng Việt, Anh và code. Giữ một sequence, ghi số draft và số ID thực trả về riêng.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] Greedy khớp từ draft đầu, khi nhận hết, từ chối đầu/giữa/cuối, qua biên ring, hết capacity và gặp EOG. Báo acceptance, ms/token, tok/s và peak VRAM.
- [ ] Lưu lệnh, manifest, log và kết quả T23 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
