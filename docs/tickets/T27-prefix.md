# T27 — Tái sử dụng một prefix cố định trong phiên

TODO · Tùy chọn · Phụ thuộc [T22](T22-tuning.md)

## Thực hiện

Chỉ mở khi nhiều yêu cầu dùng cùng phần đầu dài rồi rẽ nhánh. Nối tiếp toàn bộ lịch sử đã commit vẫn dùng T18/T20, không cần bản sao.

1. Chọn một mốc P sau khi đã commit đầy đủ phần đầu chung. Lưu ID, cấu hình, kết quả cuối và cửa sổ local theo [kiến trúc](../ARCHITECTURE.md#prefix). Dùng lại phần global tại chỗ. Không chia sẻ giữa các phiên.
2. Thử cùng prefix với hai suffix khác nhau, trong đó nhánh đầu dài hơn R để ghi đè ring. So nhánh sau khi phục hồi với một lượt prefill mới cùng ID. Thử P quanh 2048 và R, suffix rỗng, thay một ID trước P, đổi template, đổi KV, reset và lỗi giữa chừng.
3. Đo [TTFT thực](../BENCHMARK.md#schedule-ab) gồm chi phí lưu, kiểm khớp và phục hồi. Nếu thiếu VRAM cho snapshot hoặc không có lợi, giữ đường prefill mặc định. Không giảm context hoặc precision để bật cache.

## Nghiệm thu

- [ ] Cache chỉ hit đúng phiên và prefix. KV phục hồi khớp byte, logits và ID qua đối chiếu. Báo TTFT hit/miss, peak VRAM và số lượt hòa vốn.
- [ ] Lưu lệnh, manifest, log và kết quả T27 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
