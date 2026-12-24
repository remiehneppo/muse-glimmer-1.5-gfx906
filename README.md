# MI-Kernel

Engine suy luận văn bản cho **Muse Glimmer 1.5 30B trên một AMD Instinct MI50 32 GiB** (gfx906). Chỉ dùng trọng số QAT chính thức của Meta. Giữ nguyên mã INT4, scale và offset khi đổi layout cho Wave64. Target dùng W4A8, assistant DFlash-2 tùy chọn dùng W4A16. Ưu tiên chất lượng, thời gian đến token đầu và tốc độ decode cho một người dùng.

**Đang ở P0.** Repo có chuẩn CPU cho một phép chiếu W4A8, kiểm tra mẫu Meta, logic cửa sổ attention và sinh token, công cụ so logits và probe HIP. Chưa có converter hoàn chỉnh, CLI suy luận hay số đo trên MI50.

| Tài liệu | Nội dung |
|---|---|
| [Build và kiểm tra](docs/BUILD.md) | Test offline, mẫu thật, kiểm ISA, chạy probe |
| [Kiến trúc](docs/ARCHITECTURE.md) | QAT, kernel, autotuner gfx906, KV và prefix cache |
| [Kế hoạch](docs/IMPLEMENTATION_PLAN.md) | Lộ trình P0–P6, benchmark và kiểm tra hồi quy |
| [Ticket](docs/tickets/README.md) | Trạng thái, phụ thuộc, tiêu chí nghiệm thu và bằng chứng |

Bắt đầu với [kiểm tra CPU](docs/BUILD.md). Việc tiếp theo là xác minh đầy đủ checkpoint text và tokenizer ở P0.
