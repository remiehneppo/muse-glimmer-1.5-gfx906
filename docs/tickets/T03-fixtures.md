# T03 — Chuẩn CPU độc lập và tokenizer

ACTIVE · Chính · Phụ thuộc —

[Tiến độ ngoại tuyến ngày 21/12/2026](../VERIFICATION_CHECKLIST.md#group-host) · Chưa nghiệm thu toàn ticket.

[Kiểm tra trace và K03 trên host](../VERIFICATION_CHECKLIST.md#trace-host) · Chưa chạy trên GPU.

## Thực hiện

Hash file UD và tài sản tokenizer theo [kiến trúc](../ARCHITECTURE.md). Dùng NumPy CPU độc lập, mmap theo hàng và giải mã Q4_K theo công thức. Tạo hai chuẩn gồm dequant FP32 và mô phỏng làm tròn native. Lưu ID, activation block 0–3,48,51 và logits prompt ngắn. Kiểm BOS, EOS, EOT, template, tiếng Việt và code. Đối chiếu [hash của ba mẫu](../RESEARCH.md). Kiểm đẳng thức RoPE sau đổi thứ tự, cả hai epsilon, scale gộp và control token đã escape. Tái tạo thử nghiệm K/V block 0 trên tám ID từ GGUF bằng NumPy. Dùng fixture ngắn cho T18. Chuẩn bị công cụ teacher forcing theo lớp cho T22, kiểm chấm đúng ID kế tiếp qua biên chunk bằng mẫu nhỏ. Ghim hàng Gate, Up, Down cùng chỉ số, các cặp hàng kề và activation đầu vào tương ứng trước/sau K03. T08/T07/T20a lấy cùng mẫu kiểm đúng, đọc đủ ma trận thật từ GGUF để đo tốc độ. Ghim riêng tuning và holdout theo nguồn. Chỉ mở holdout sau khi khóa cấu hình tại T22. Không lấy fixture bắt buộc từ llama.cpp.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] Hash khớp LFS, tái tạo IDs và fixture, có mẫu zero, biên và ngẫu nhiên. Tái hiện 3 hash ID, kiểm BOS, escape, RoPE và cả hai chuẩn CPU.
- [ ] Lưu lệnh, manifest, log và kết quả T03 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
