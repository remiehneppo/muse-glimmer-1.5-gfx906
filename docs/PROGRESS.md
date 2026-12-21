# Tiến độ triển khai MI-Kernel

Cập nhật trang này cùng mỗi mốc code. Ghi ngày, ticket, phạm vi thực sự đã chạy, bằng chứng tái lập, phần còn thiếu và bước kế tiếp. Tra lịch sử bằng `git log --oneline -- docs/PROGRESS.md`. Trạng thái nghiệm thu nằm trong [bảng ticket](tickets/README.md) và [checklist](VERIFICATION_CHECKLIST.md).

## 21/12/2026 · T03, T05, T15, T17–18 · Sau 32289f9

- [Đối chiếu từng block](VERIFICATION_CHECKLIST.md#trace-host) đã qua 9 phép thử trên CPU. C++ tính lại mã, scale và tổng nhóm của activation FFN từ bốn block đầu. Tách lỗi K03 khỏi sai lệch tích lũy từ đầu vào.
- Đã cross-compile đường đọc lại cache và ghi trace cho block 0–3, 48, 51. Chờ GGUF đầy đủ, SHA256, fixture T03 và MI50. Khi có card, kiểm T00/T02 rồi dùng [lệnh trace](BUILD.md#layer-trace) sau các kiểm thử kernel.

## 21/12/2026 · T16 · 32289f9

- [Dự toán VRAM và kiểm tra thiếu bộ nhớ](VERIFICATION_CHECKLIST.md#arena-host) dùng chung layout với HIP. Đã kiểm biên cấp phát trên CPU và cross-compile. Giảm 27.095.552 byte scratch ở C=8192, U=512.
- Chờ đo upload, RSS, peak VRAM và xác nhận kết quả sau khi dùng chung scratch trên MI50.

## 21/12/2026 · T03, T11–12, T15, T21 · d5c8c41

- [Chuỗi bốn block thật](VERIFICATION_CHECKLIST.md#group-host) đã chạy trên CPU với tám ID. Đã thêm mô phỏng KV QG/Q và đối chiếu với P1. File đầy đủ vẫn đang tải, chưa nghiệm thu T03.
- [Kernel attention](../src/graph.hpp) duyệt tối đa hai vùng liên tiếp, tính scratch theo capacity. Đã kiểm chỉ số trên CPU và cross-compile. Chưa đo trên MI50.
- [Lệnh chấm chất lượng](BUILD.md) đối chiếu ID, nhãn, cosine, top-1, top-5, PPL và vị trí đầu lệch top-1. Đã kiểm bằng dữ liệu tổng hợp. T22 vẫn chưa mở holdout.
- Tiếp theo kiểm SHA256 toàn model, sinh hai bộ fixture thật và so logits của 52 block. Tách tuning và holdout. Khi có card chạy T00 và T02 trước.

## 21/12/2026 · T03, T07, T08, T20a · 6a881c1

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
