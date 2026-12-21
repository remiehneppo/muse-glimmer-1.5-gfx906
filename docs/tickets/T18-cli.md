# T18 — CLI text độc lập

ACTIVE · Chính · Phụ thuộc [T15](T15-block.md), [T17](T17-sampling.md)

[Kiểm tra trace và K03 trên host](../VERIFICATION_CHECKLIST.md#trace-host) · Chưa chạy trên GPU.

## Thực hiện

Build sạch core và frontend offline. Chạy 52 block M=1 tuần tự trên prompt ngắn. So ID và logits với T03. Kiểm sai số W4A8 so dequant FP32 riêng với sai số triển khai. Đo tg128 bằng dãy ID cố định theo [benchmark](../BENCHMARK.md). Kiểm riêng greedy dừng tự nhiên, gồm EOS/EOT ngay ở ID đầu, EOT trong prompt, ID cuối chưa forward, hit prefix, reset, hết context và lỗi sau ghi KV. Kiểm dependency theo [benchmark](../BENCHMARK.md).

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] Build và chạy offline thiếu llama.cpp/GGML. Đo tg128 trên ID cố định. Kiểm riêng greedy dừng tự nhiên, hai chuẩn số học, EOS/EOT, BOS, prefix, reset và lỗi biên.
- [ ] Lưu lệnh, manifest, log và kết quả T18 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
