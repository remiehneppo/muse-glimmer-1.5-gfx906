# T24 — K21 Vision

TODO · Tùy chọn · Phụ thuộc [T22](T22-tuning.md)

## Thực hiện

Chỉ nghiên cứu projector 1.5 độc lập ngoài bản text. Ghim hash riêng, kiểm vị trí ij, pooling video, merge và chèn embedding theo Transformers.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] So số token, embedding và logits cho ảnh vuông, chữ nhật và clip ngắn. Báo TTFT và VRAM riêng.
- [ ] Lưu lệnh, manifest, log và kết quả T24 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
