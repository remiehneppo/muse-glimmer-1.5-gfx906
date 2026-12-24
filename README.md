# MI-Kernel

Dự án phát triển engine suy luận văn bản cho **Muse Glimmer 1.5 30B trên một AMD Instinct MI50 32 GiB (gfx906)**. Chỉ dùng trọng số QAT chính thức của Meta. Khi đổi layout cho Wave64 phải giữ nguyên mã INT4, scale và offset. Target dùng W4A8, assistant DFlash-2 tùy chọn dùng W4A16.

**Hiện có thể kiểm tra một phép chiếu W4A8 trên CPU và build probe HIP.** Chưa có converter toàn model, kernel suy luận HIP, CLI sinh văn bản hay số đo runtime trên MI50.

| Muốn làm gì? | Bắt đầu ở đâu? |
|---|---|
| Build, chạy test hoặc kiểm mẫu thật | [Hướng dẫn chạy](docs/BUILD.md) |
| Xem code hiện có và thiết kế dự kiến | [Kiến trúc](docs/ARCHITECTURE.md) |
| Chọn việc tiếp theo và ghi bằng chứng | [Bảng tiến độ](docs/tickets/README.md) |
| Xem thứ tự triển khai và cách đo | [Kế hoạch P0–P6](docs/IMPLEMENTATION_PLAN.md) |

Từ gốc repo, dùng Python 3.10 trở lên để xem checklist mà không cần cài NumPy, ROCm hay tải model.

~~~sh
python3 -m tools.progress
python3 -m tools.progress --phase P0
~~~

Ưu tiên [xác minh ba shard text](docs/tickets/P0-foundation.md#p0-02), sau đó [kiểm tokenizer](docs/tickets/P0-foundation.md#p0-03). Trong lúc chờ MI50, có thể tiếp tục [chuẩn CPU và repack](docs/tickets/P1-converter.md).
