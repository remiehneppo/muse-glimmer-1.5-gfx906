# T20 — K17 và K18 · Tối ưu prefill và TTFT

TODO · Chính · Phụ thuộc a sau [T07](T07-gemv.md), b sau a và [T18](T18-cli.md)

## Thực hiện

**T20a sau T07**. Thử K17 trên Gate/Up và Down ở M=16,64,512 và đuôi 65. Tái sử dụng K03/K04 và layout gốc. Kiểm số học, LDS và spill trước khi tối ưu GEMV hoặc repack. Đây là phép thử shape, chưa đo TTFT.

**T20b sau T18 và T20a**. Hoàn thiện K17 và K18 FP16. So M=1 với tiled, kiểm ring tại W và R, mask từng query, phần dư và append. Đo prompt mới, quét microbatch theo [T20](../BENCHMARK.md). T21 dùng lại đường này.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] T20a kiểm K17 trên FFN. T20b so pp512/2048/8192, cold và warm TTFT, append, tg128 và peak. Kiểm M=1,5,6,16,17,32,33,48,49,64,65,512, biên W và R, phần dư và token cuối.
- [ ] Lưu lệnh, manifest, log và kết quả T20 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
