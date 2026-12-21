# T25 — Cache trọng số native ngoại tuyến

TODO · Tùy chọn · Phụ thuộc [T22](T22-tuning.md)

## Thực hiện

Chỉ mở nếu T22 giữ một layout repack ổn định và T16 cho thấy chi phí chuyển đổi đáng kể trên đường tới token đầu. So thời gian đọc thêm do cache lớn với thời gian repack tiết kiệm được. Nếu không có lợi, ghi SKIPPED.

- Tái sử dụng phép chuyển T16 để tạo file riêng theo thứ tự nạp, ghi tạm rồi đổi tên nguyên tử. Giữ GGUF gốc bất biến. Ghi SHA256 nguồn đã xác minh, phiên bản layout, target gfx906, vai trò, shape, offset, alignment, kích thước và checksum dữ liệu.
- Kiểm khớp nguồn đã ghim, target, phiên bản, bảng dự kiến, giới hạn và checksum trước upload. Chỉ nhận cache do quy trình tin cậy tạo. Báo rõ cache sai, dùng lại đường GGUF đã kiểm nếu có, không tự chạy mã từ file.
- So cùng thiết bị, cùng context, cùng kiểm tính toàn vẹn ở hai đường. Tính cold TTFT, dung lượng đĩa, thời gian tạo một lần và số lần khởi động hòa vốn. Giữ CLI chạy được chỉ với GGUF.

## Nghiệm thu

- [ ] Cache khớp byte trên GPU và logits với repack lúc load. Từ chối cache hỏng hoặc sai phiên bản. Báo cold TTFT và điểm hòa vốn.
- [ ] Lưu lệnh, manifest, log và kết quả T25 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
