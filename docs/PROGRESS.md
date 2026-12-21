# Tiến độ triển khai MI-Kernel

Cập nhật trang này cùng mỗi mốc code. Ghi ngày, ticket, phạm vi thực sự đã chạy, bằng chứng tái lập, phần còn thiếu và bước kế tiếp. Tra lịch sử bằng `git log --oneline -- docs/PROGRESS.md`. Trạng thái nghiệm thu nằm trong [bảng ticket](tickets/README.md) và [checklist](VERIFICATION_CHECKLIST.md).

## 21/12/2026 · T03, T07, T08, T20a · Sau b057362

- Đã kiểm năm cách bố trí weight trên host. Bộ benchmark đối chiếu B/C/D/E FP32 lần lượt với A và ghi riêng thời gian pack. Đã cross-compile, chờ thời gian thực trên MI50.
- [Kết quả số học](VERIFICATION_CHECKLIST.md#layout-host) trên FFN của hai block thật loại hệ số gộp FP16 160 B. Giữ activation INT8, KV P1 và Q4_K gốc. Chưa chọn layout tăng tốc.
- Tiếp theo kiểm cả nhóm 0–3, đặc biệt block 3 global, và các biên cache.

## 21/12/2026 · Prototype C++20/HIP · b057362

| Ticket | Đã triển khai và kiểm tra | Chưa xác nhận |
|---|---|---|
| T00, T02 | Build ROCm 7.14.0-3, ELF gfx906 Wave64, dot4 và dot2. Probe đã link. | Thiếu /dev/kfd. Chưa dispatch, đo HBM hoặc chọn stack. |
| T03, T16 | Chỉ mục 731 tensor, kiểm file lỗi, ba mẫu tokenizer, K/V, FFN và block 0 thật trên tám ID. Lịch 52 block với trọng số thu nhỏ. | GGUF tải dở. Chờ SHA256 LFS toàn file, fixture 52 block thật và đo upload. |
| T04–T09, T14, T20a | Kiểm repack 148 B trên CPU. GEMV, GEMM và phép so FFN gốc với 148 B đã biên dịch. Engine dùng 144 B gốc. | Cần tách tác động của metadata và ghép hàng. Chưa có số đo GPU. |
| T10–T13, T15, T17–T18, T20b, T21 | Đã biên dịch attention, cache P1/QG/Q, sampler, CLI và benchmark. CPU kiểm biên ring, điều kiện dừng, điều kiện nối prefix và input lỗi. | Chưa xác minh KV, reset, logits, sinh text hay tốc độ trên MI50. |
| T22 | Chưa mở holdout. | Chờ cấu hình đã khóa sau T21. |

[Build và chạy lại](BUILD.md) · [Log kiểm chứng và sai số block 0](VERIFICATION_CHECKLIST.md#offline) · [Thứ tự nghiệm thu](IMPLEMENTATION_PLAN.md)
