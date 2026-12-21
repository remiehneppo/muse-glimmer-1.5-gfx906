# T03 — Chuẩn CPU độc lập và tokenizer

TODO · Chính · Phụ thuộc —

## Thực hiện

Hash file UD và tài sản tokenizer theo [kiến trúc](../ARCHITECTURE.md). Dùng NumPy CPU độc lập, mmap theo hàng và giải mã Q4_K theo công thức. Tạo hai chuẩn gồm dequant FP32 và mô phỏng làm tròn native. Lưu ID, activation block 0–3,48,51 và logits prompt ngắn. Kiểm BOS, EOS, EOT, template, tiếng Việt và code. Đối chiếu [hash của ba mẫu](../RESEARCH.md). Kiểm đẳng thức RoPE sau đổi thứ tự, cả hai epsilon, scale gộp và control token đã escape. Tái tạo thử nghiệm K/V block 0 trên tám ID từ GGUF bằng NumPy. Tạo trước mẫu nhỏ và tập teacher forcing theo lớp dùng chung cho T18 và T22. Tách holdout. Không lấy fixture bắt buộc từ llama.cpp.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] Hash khớp LFS, tái tạo IDs và fixture, có mẫu zero, biên và ngẫu nhiên. Tái hiện 3 hash ID, kiểm BOS, escape, RoPE và cả hai chuẩn CPU.
- [ ] Lưu lệnh, manifest, log và kết quả T03 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
