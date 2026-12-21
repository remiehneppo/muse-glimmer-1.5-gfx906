# T08 — K06 Repack

TODO · Tùy chọn · Phụ thuộc [T07](T07-gemv.md), [T20](T20-prefill.md)

## Thực hiện

So native gốc và repack cùng SHA. Kiểm padding K=4096, peak load, hỗ trợ GEMV, GEMM và phần dư. Nếu thiếu consumer giữ layout gốc cho tensor đó từ lúc load.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] Đảo layout khớp byte, so kết quả GEMV/GEMM, peak VRAM và thời gian load.
- [ ] Lưu lệnh, manifest, log và kết quả T08 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
