# ADR-0004 · DFlash-2 với sampling trên MI50

Ngày 2026-12-30 · T3 · CLI và gateway trực tiếp mặc định `off`. Riêng [launcher 256K](../../tools/serve.sh) mặc định dùng probabilistic block 4 theo [phép đo MI50](../results/mi50-dflash-auto.md).

## Quyết định

Giữ nguyên đường greedy và thêm hai cách xác minh khi có assistant, prompt văn bản và Top-K từ 2 đến 64. Target chạy grouped W4A8 với Global Q4 KV mặc định. Assistant chỉ dùng W4A16/BF16, kể cả khi target gắn LoRA. Prompt lookup vẫn dành cho greedy.

- Sample-and-Match dùng argmax của assistant và một lần rút target cho mỗi hàng. Chỉ phát prefix khớp và token đầu tiên khác, hoặc thêm token thưởng khi khớp hết.
- Probabilistic lấy mẫu trong 16 ứng viên sau khi tính điểm theo token trước. Lưu phân phối Q thực tế. P dùng nhiệt độ và Top-K/Top-P của target. Với token x, chấp nhận nếu Q(x) > 0 và u Q(x) < P(x). Khi từ chối, rút từ phần dương của P − Q. Nếu tổng bằng 0 do làm tròn, dùng mẫu target đã có.
- Dùng trạng thái xorshift64* của target làm chỉ mục cho hai luồng số ngẫu nhiên tách miền. Mỗi hàng có con trỏ RNG sau hàng đó. Callback quyết định số hàng thực sự phát trước khi cập nhật con trỏ. Snapshot cũ vẫn đủ thông tin để tiếp tục sinh.
- Verify dùng lịch attention của decode. Chỉ nhánh greedy dùng đầu ra argmax hợp nhất. Nhánh sampling tận dụng workspace logits, nhân hệ số đầu ra và softcap như target. Không đưa logits về host. HIP Graph selector phân biệt hai cách chọn, đọc nhiệt độ và số ngẫu nhiên trên thiết bị. Graph sampler chỉ tồn tại trong request.
- Auto dùng chi phí đo trực tiếp theo sáu khoảng context, EMA và ngưỡng 5%. Hiệu chỉnh lần đầu từ target và block 4, dùng lại số đo trong tiến trình nếu cấu hình sampler tương thích. Sau cập nhật [đo trên MI50](../results/mi50-dflash-auto.md), Auto dùng tỷ số thời gian và số token phát đã được làm mượt riêng. Thử probabilistic 4 trước. Khi không đạt lợi ích 5%, thử Sample-and-Match 4. Nếu cả hai không đạt thì nghỉ 16 bước và thử lại từ 4. Chỉ mở rộng khi trung bình đạt ít nhất 70% số hàng block và còn đủ ngân sách đầu ra. Không dùng trace hay profile để cập nhật số đo liên request.

## Hệ quả và nghiệm thu

Không đổi `PrefixKey`, định dạng snapshot hay khóa graph decode. Sample-and-Match phải trùng ID với target trên lịch cố định. Probabilistic cần kiểm định phân phối và khả năng lặp với cùng lịch. Auto phụ thuộc thời gian chạy nên lịch có thể thay đổi. Đối chiếu [số đo](../results/mi50-p20.md) và [checklist](../tickets/P20-sampling.md) trước khi đổi mặc định. Nhánh sampling tính softcap khi đọc logits để chọn Top-K. Nhánh greedy giữ argmax hợp nhất.
