# Kế hoạch triển khai

Ưu tiên target text trên một MI50 32 GiB, batch một người dùng. [Kiến trúc](ARCHITECTURE.md) quy định dữ liệu và số học. [Bảng ticket](tickets/README.md) là nơi duy nhất cập nhật tiến độ.

| Giai đoạn | Kết quả cần có trước khi đi tiếp |
|---|---|
| P0 · Nguồn và thiết bị | Ghim và kiểm checkpoint, tokenizer. Chạy probe GPU trước benchmark. Có thể làm P1 trên CPU trong lúc chờ card |
| P1 · Converter và chuẩn CPU | Đảo được toàn bộ layout, bảo toàn bit, có chuẩn projection và trace theo lớp. Thử định dạng trong RAM trước khi khóa ABI |
| P2 · HIP | Chọn layout theo phép đo FFN và attention projection, kiểm độ chính xác, đóng phiên bản file target đầu tiên |
| P3 · Autoregressive | Chạy 52 block, CLI, prefill, decode và reset với KV FP16. Chốt chất lượng và hiệu năng target độc lập |
| P4 · Context dài | So KV global Q4 với FP16. Công bố context lớn nhất đã chạy đạt cả chất lượng và giới hạn VRAM |
| P5 · DFlash-2 | Chỉ bật drafter nếu tăng tốc toàn chu kỳ và xác minh đúng token |
| P6 · PTQ có điều kiện | Chỉ mở khi có bằng chứng nút thắt ở lưới weight, nguồn trước quant và dữ liệu calibration độc lập |

## Đối chứng

Giữ Unsloth Q4_K trong lịch sử ở commit trước khi chuyển hướng. Mở riêng để dùng loader, fixture và benchmark cũ. Chạy từ gốc repo với working tree đích chưa tồn tại.

~~~sh
git worktree add --detach ../mi-kernel-q4k d3b1ba88da71ab3e3f9ad34348f6b218cf10b6d2
~~~

Làm theo `docs/BUILD.md` trong worktree đó. Đối chứng này chưa được nghiệm thu trên MI50. So cùng GPU, prompt, ID, context, giới hạn sinh và chế độ KV. So từng backend với chuẩn riêng để tìm lỗi triển khai. Khi so chất lượng giữa checkpoint, dùng cùng tập đánh giá và kiểm tra tokenizer trước.

## Quy trình nghiệm thu

1. Ghi revision code, hash dữ liệu, compiler, driver, GPU, xung, nhiệt độ và cấu hình. Tách calibration, tuning và holdout. Chốt ngưỡng chất lượng trước khi mở holdout.
2. Kiểm tuyệt đối mã, bit scale/offset, tổng nhóm và dot INT32. Với output FP32 đo sai số L2 tương đối và sai số tuyệt đối cực đại, dùng sai số tuyệt đối khi chuẩn bằng 0. So riêng logits với chuẩn Meta, báo PPL, cosine, top-1, top-5 và vị trí lệch đầu tiên. Chấm thêm code, tiếng Việt và tool calling.
3. Benchmark cùng đầu vào sau warm-up, xen kẽ các biến thể, ghi số lần và p50/p95. Tách thời gian convert, tải, TTFT, prefill, decode, peak VRAM và điện năng nếu đo được. Báo GB/s theo byte thực của layout. Đo cả thời gian toàn bước gồm A8, KV, lm_head và chọn token.
4. Chỉ đổi mặc định khi đạt ngưỡng chất lượng và cải thiện thời gian hoặc bộ nhớ theo workload đã chốt. Ghi log và giới hạn còn lại vào ticket. Không dùng peak lý thuyết hoặc kết quả cross-compile làm số đo runtime.
