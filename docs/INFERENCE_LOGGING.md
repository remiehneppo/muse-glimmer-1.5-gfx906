# Theo dõi inference trên MI50

Preset `tools/serve.sh` ghi JSONL mức `info` vào `.local/logs/inference.jsonl`. Mỗi tệp tối đa khoảng 32 MiB, giữ ba bản cũ `.1` đến `.3`. Khi chạy `tools.server` trực tiếp, log đi vào stderr trừ khi có `--log-file PATH`. Các mức `--log-level` gồm `debug`, `info`, `warning` và `error`. Log truy cập của Uvicorn vẫn riêng.

## Dashboard đa phiên

Tổng quan và Luồng Inference hiển thị cùng các slot. Tốc độ mỗi slot là trung bình từ token đầu tiên. Tổng decode cộng các tốc độ này cho các lượt đang chạy. Batch gần nhất cho biết số phiên trong lần xử lý gần nhất mà worker báo về. Số slot bận có thể cao hơn batch khi có phiên đang prefill hoặc chờ ACK. Hàng đợi liệt kê request chờ trong bộ điều phối native phía gateway, không bao gồm thời gian chuẩn bị prompt. Chỉ request của workspace đã xác thực được hiển thị. Khi dùng nhiều workspace, máy chủ ẩn chuỗi thời gian chung.

Mục KV Cache & VRAM tách cấu hình L1 khỏi dung lượng còn dành cho cache sau khi cấp chỗ cho các slot. Trước phản hồi cấp slot đầu tiên, giao diện chỉ biết ngân sách cấu hình.

Kiểm tra giao diện bằng `python tests/dashboard_ui.py` trong môi trường có Playwright và Chromium. Đặt `CHROMIUM_PATH` nếu dùng binary cục bộ. Bài kiểm tra dùng snapshot mô phỏng và không cần GPU.

## Bật trace cho một khoảng thời gian

Với preset đã chạy phiên bản mới, thực hiện từ gốc repo. Mặc định trace tắt.

```bash
touch .local/trace.enabled
# Tái hiện lỗi hoặc chạy tác vụ cần đo trong Pi.
rm -f .local/trace.enabled
```

Gateway kiểm tra tệp sau khi lấy lượt chạy, trước khi gửi request xuống GPU. Tạo hoặc xóa tệp không ảnh hưởng request đang chạy. Trace áp dụng cho mọi client trong khoảng này. Có thể đổi đường dẫn bằng `--trace-flag PATH`. Cờ `--trace` buộc bật cho cả tiến trình, kể cả khi xóa tệp. Preset cũng nhận `MUSE_LOG_FILE`, `MUSE_LOG_LEVEL`, `MUSE_TRACE_FLAG` và `MUSE_TRACE=1`.

CLI `muse-run` và `tools.chat` nhận `--trace` và ghi layer ra stderr. Khi dùng giao thức JSONL native, có thể gửi `"trace_layers":true` cùng `request_id` trên một request. Đường HTTP chỉ nhận quyết định trace từ cấu hình máy chủ. Nếu tự mở pipe stderr, phải đọc liên tục để tránh chặn engine.

## Tìm lỗi theo request

```bash
tail -F .local/logs/inference.jsonl | jq --unbuffered -c 'select(.event != "layers" and .event != "layers_start")'
jq -c --arg id 'req_123' 'select(.request_id == $id)' .local/logs/inference.jsonl
```

Lấy ID từ header `X-Request-Id` hoặc dashboard. Log ghi thời gian UTC. Dùng `request_id` để ghép sự kiện vì stdout và stderr của engine được đọc bởi hai luồng riêng.

- `engine_start` ghi PID, cấu hình và trạng thái khởi động lại. Xem thêm `engine_stderr`, `request_error`, `cancel` và `engine_stop` khi xử lý lỗi.
- `queued` và `request_start` ghi thời gian tokenizer, hàng đợi, số token đầu vào, sampler và việc có bật trace. `first_token.elapsed_ms` tính từ lúc vào hàng đợi đến token đầu tiên backend nhận.
- `request_end` ghi trạng thái, timing IPC, TTFT, throughput, p50/p95 decode, lượng KV tái sử dụng, thời gian lưu/khôi phục, HIP Graph, VRAM và DFlash khi có thống kê. Các request lỗi hoặc bị hủy có thể thiếu số liệu hoặc có giá trị 0.
- `layers_start` đánh dấu đầu lượt. Khi có exception trong vòng layer, `layers_aborted.submitted` là số mốc đã gửi vào stream. Lỗi GPU bất đồng bộ có thể xuất hiện sau layer gây lỗi.
- `layers` chứa `phase`, `pos`, `rows` và mảng `layers` với chỉ số `layer` bắt đầu từ 0 cùng `gpu_us` đo bằng HIP events. Target có 52 layer cho `prefill`, `decode` hoặc `verify`. Vision có 50 layer cho mỗi frame. Assistant ghi `draft` và `draft_commit` khi thực sự chạy. Cache hit có thể bỏ qua prefill.

Không ghi nội dung prompt, token sinh, ảnh hoặc header xác thực vào sự kiện inference. Log chứa ID, cấu hình và thông báo lỗi của engine. Kiểm tra trước khi chia sẻ.

## Xếp hạng thời gian layer

```bash
.venv/bin/python -m tools.trace_summary --phase decode --top 10
.venv/bin/python -m tools.trace_summary --phase prefill --request-id req_123
.venv/bin/python -m tools.trace_summary .local/logs/inference.jsonl.1 --phase verify
```

So sánh các hàng có cùng phase và số dòng đầu vào. Trace tạm bỏ qua HIP Graph của target và assistant, ghi mốc sau từng layer và đồng bộ ở cuối mỗi lượt. Thời gian giữa các mốc có thể gồm khoảng GPU chờ host. Tổng thời gian layer không bao gồm toàn bộ embedding, LM head, sampling và IPC. Khi đo throughput thực tế, tắt trace và dùng `request_end` để đối chiếu.
