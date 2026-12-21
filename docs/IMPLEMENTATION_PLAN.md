# Kế hoạch engine độc lập

**Đích nghiệm thu** — Build sạch và sinh text trên MI50 32 GiB với Muse-Glimmer 1.5 UD-Q4_K_XL. Không cần checkout, cài đặt, artifact sinh bởi hay tiến trình llama.cpp/GGML/Furnace. [20 ticket chính và 5 tùy chọn](tickets/README.md). Các mã giữ nguyên để truy vết, thứ tự theo phụ thuộc.

| Gate | Việc bắt buộc | Bằng chứng |
|---|---|---|
| G0 · Dữ liệu và GPU | T00, T03 độc lập. T02 sau HIP smoke. | Nhận diện MI50, dot4, băng thông, hash GGUF, token và fixture CPU tự tái tạo. T01 chỉ để đối chiếu ngoài. |
| G1 · Projection và loader | T16 cùng T04–07, T09. T20a sau T07 | Nạp đúng bảng, kiểm đủ shape, norm và GEMV M=1 trên hàng thật. Kiểm lỗi dữ liệu trước upload. Đo Gate/Up và Down cả GEMV và GEMM sớm trước khi khóa layout. |
| G2 · Một nhóm layer | T10 → T11 và T12 → T13. T14 song song. T15 ghép block. | So block 0 và 3 trước, sau đó 0–3 và 48,51. Kiểm biên cửa sổ 2048, biên vật lý R, global mask và residual bằng KV FP16. |
| G3 · Text độc lập | T17 và T18 | Chạy tuần tự M=1 qua 52 block, greedy và CLI offline. Đối chiếu riêng CPU mô phỏng và dequant FP32 trên prompt ngắn trước khi ghép GEMM. Chưa kết luận tốc độ prefill. |
| G4 · Prefill và Q8 | T20b sau T18 và T20a, sau đó T21 | Chốt đường tiled FP16 và kiểm append trước. Đo Q8 global rồi Q8 toàn bộ trên cùng đường chạy. |
| G5 · Nghiệm thu | T22 | Holdout, TTFT, peak VRAM, tg128 và chất lượng ở từng depth. Chứng minh build và chạy cô lập. Chỉ công bố mốc đã đo. |

```mermaid
flowchart LR
    T00 --> T02
    T03 --> T16
    T00 --> T16
    T02 --> T04
    T03 --> T04
    T02 --> T05
    T03 --> T05
    T04 --> T06
    T05 --> T06
    T06 --> T07
    T04 --> T09
    T07 --> T10
    T09 --> T10
    T10 --> T11
    T10 --> T12
    T11 --> T13
    T12 --> T13
    T07 --> T14
    T09 --> T14
    T13 --> T15
    T14 --> T15
    T16 --> T15
    T07 --> T17
    T09 --> T17
    T15 --> T18
    T17 --> T18
    T07 --> T20a
    T20a --> T20b
    T18 --> T20b
    T20b --> T21
    T20b --> T22
    T21 --> T22
```

T20a và T20b là hai bước trong cùng [T20](tickets/T20-prefill.md). T20a là phép thử độc lập trên ma trận thật, có thể làm cùng G2. Chỉ đóng T20 khi T20b qua đường end-to-end. Không kéo thời gian chạy 128K vào vòng phát triển kernel.

## Khi nào đổi hướng

| Dấu hiệu | Hành động |
|---|---|
| Compile gfx906 thành công nhưng launch thất bại | Giữ log từng lớp theo [T00](ROCM_MI50.md), chạy cùng binary và stack tương ứng trên card, đối chiếu host. Chưa tune kernel khi dot4 chưa khớp CPU. |
| FFN đã vượt ngân sách 20 hoặc 25 ms | Ưu tiên truy cập weight, unpack, giảm spill và chia sẻ activation. Chưa chi thời gian cho graph hay sampler nhằm đạt mốc đó. |
| GPU khớp CPU mô phỏng nhưng logits lệch dequant | Tách sai số W4A8 khỏi KV theo [bảng nghiệm thu](BENCHMARK.md). Chỉ thử dot2 cho projection gây lỗi. |
| Độ trễ tăng nhanh theo depth | So direct và split có tính merge. Xác định thời gian global trước khi đổi KV. Không suy tốc độ từ số byte cấp phát. |
| QG/Q không qua chất lượng hoặc chậm | Giữ P1 mặc định. Chỉ phát hành tùy chọn tiết kiệm đã qua chất lượng và có lợi về peak. |

## Chi phí cần kiểm soát

- T01 tách khỏi build và CI bắt buộc. T08 repack chỉ mở nếu layout gốc nghẽn đọc hoặc unpack. T19 HIP Graph cần trace xác nhận khoảng trống launch. T23 speculative và T24 vision là nghiên cứu tiếp theo ngoài bản text. Không đưa drafter, projector hoặc backend phụ vào core mặc định.
- Dùng tỷ lệ thời gian f trên đường quyết định độ trễ và mức tăng riêng s. Dự báo S = 1/(1−f+f/s). Để tăng throughput 3% cần thu hồi ít nhất 2,91% thời gian. Chỉ áp dụng tiêu chí này cho tối ưu thêm, không bỏ qua chức năng cần cho bản độc lập.
- Sau mỗi thay đổi đo lại phép tương ứng, T15 nếu đổi block, T16 nếu đổi layout và T18/T20/T21 trước T22. Đo 8K trước, 32K/128K sau. Lưu kết quả âm và giữ bản native đã qua kiểm đúng nếu biến thể mới không đạt. Xem [benchmark](BENCHMARK.md) và [checklist](VERIFICATION_CHECKLIST.md).
