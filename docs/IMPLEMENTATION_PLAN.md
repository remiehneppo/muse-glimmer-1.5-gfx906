# Kế hoạch engine độc lập

**Đích nghiệm thu** — Build sạch và sinh text trên MI50 32 GiB với Muse-Glimmer 1.5 UD-Q4_K_XL. Không cần checkout, cài đặt, artifact sinh bởi hay tiến trình llama.cpp/GGML/Furnace. [21 ticket chính và 7 tùy chọn](tickets/README.md). Các mã giữ nguyên để truy vết, thứ tự theo phụ thuộc.

## Triển khai khi chưa có card

Phụ thuộc trong sơ đồ bên dưới điều khiển thứ tự **nghiệm thu**. Có thể viết code, làm mẫu CPU và cross-compile trước khi T00/T02 qua trên card. ACTIVE chỉ ghi nhận đã bắt đầu. Giữ nguyên ô nghiệm thu chưa qua. Xem [cách tái lập](BUILD.md) và [bằng chứng](VERIFICATION_CHECKLIST.md#offline).

- Kiểm host gồm chỉ mục, từ chối file lỗi, số học, repack, tokenizer và lịch 52 block thu nhỏ. Mốc T03 đầy đủ cần hash toàn file, hai bộ fixture thật và dữ liệu đánh giá đã ghim.
- Kiểm compiler gồm build, link và đọc ISA. Dùng Q4_K gốc trong engine, P1 mặc định, QG/Q và layout 148 B là thử nghiệm. Chưa quyết định tối ưu dựa trên số thanh ghi.
- Khi có MI50, chạy T00 → T02 trước, kiểm projection và attention riêng, đối chiếu T15/T18 trước khi đánh giá prefill. Chỉ đóng T20a khi đã đo hai đường trên cùng card. T22 vẫn chờ khóa cấu hình.

## Các mốc nghiệm thu

| Gate | Việc bắt buộc | Bằng chứng |
|---|---|---|
| G0 · Dữ liệu và GPU | T00, T03 độc lập. T02 sau HIP smoke. | Nhận diện MI50, dot4, băng thông, hash GGUF, token và fixture CPU tự tái tạo. T01 chỉ để đối chiếu ngoài. |
| G1 · Projection và loader | T04 và T05 → T06 → T08 → T07 → T20a. T09 sau T04. T16 sau T20a | Kiểm repack trên mẫu CPU trước. Đo Gate/Up và Down bằng GEMV và GEMM trên cùng layout. Chọn ứng viên tạm cho loader. Kiểm lỗi trước upload và peak VRAM. |
| G2 · Một nhóm layer | T10 → T11 và T12 → T13. T14 sau T09 và T20a, có thể làm cùng T16. T15 ghép block. | So block 0 và 3 trước, sau đó 0–3 và 48,51. Kiểm biên cửa sổ 2048, biên vật lý R, global mask và residual bằng KV FP16. |
| G3 · Text độc lập | T17 và T18 | Chạy tuần tự M=1 qua 52 block, greedy và CLI offline. Đối chiếu riêng CPU mô phỏng và dequant FP32 trên prompt ngắn trước khi ghép GEMM. Chưa kết luận tốc độ prefill. |
| G4 · Prefill và Q8 | T20b sau T18 và T20a, sau đó T21 | Chốt đường tiled FP16 và kiểm append trước. Đo Q8 global rồi Q8 toàn bộ trên cùng đường chạy. |
| G5 · Nghiệm thu | T22 | Khóa ứng viên từ tập tuning trước khi mở holdout. Xác nhận P1 và từng chế độ được giữ, TTFT, peak VRAM, tg128 và chất lượng ở từng depth. Chứng minh build và chạy cô lập. Chỉ công bố mốc đã đo. |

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
    T06 --> T08
    T08 --> T07
    T04 --> T09
    T07 --> T10
    T09 --> T10
    T10 --> T11
    T10 --> T12
    T11 --> T13
    T12 --> T13
    T20a --> T14
    T20a --> T16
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

T20a và T20b là hai bước trong cùng [T20](tickets/T20-prefill.md). T20a dùng mẫu T03 để kiểm Y rồi đọc đủ ma trận FFN thật để đo. Giai đoạn này chưa cần T16 hay logits T18. Khi đã có các đầu vào khác, T14 và T16 chỉ chờ [mốc T20a](tickets/T20-prefill.md#t20a), không chờ đóng T20. Có thể chuẩn bị trước phần kiểm header và offset của T16. Chỉ đóng T20 khi T20b qua đường end-to-end. Không kéo thời gian chạy 128K vào vòng phát triển kernel.

## Thứ tự tối ưu

1. Đo [layout Wave64](adr/0006-wave64-layout.md) theo [ma trận A/B](BENCHMARK.md#layout-ab). T08 bắt buộc khảo sát. Giữ nguyên GGUF và một bản weight thường trú cho mỗi tensor.
2. Sau khi cố định weight, lần lượt thử tách mã K03 khỏi scale/tổng, ghép SwiGLU với K03 ở T14, rồi tối ưu M nhỏ ở T20b. So từng thay đổi với mốc đã qua kiểm đúng. Mục tiêu pp512 là 400–500 tok/s, thăm dò 600. Chưa có benchmark MI50 xác nhận.
3. T07 và T20a lưu ISA của cấu hình đã chọn. Nếu còn phụ thuộc bộ nhớ trong vòng lặp, so nạp trước một bước với bản gốc theo [quy trình đo](BENCHMARK.md#schedule-ab). Giữ nguyên số học theo [ADR 0002](adr/0002-q4k-w4a8.md). Không mở nhánh W4A4 khi thiếu tốc độ.
4. Chỉ sau T22 mới xét [T25](tickets/T25-converter.md) nếu thời gian repack khi nạp đủ lớn. Không đưa converter vào đường bắt buộc.

T21 hoàn tất việc chọn trên tập tuning. [T22](BENCHMARK.md#release) xác nhận các lựa chọn đã khóa. T21 bắt buộc đánh giá cả P1/QG/Q, bản phát hành có thể chỉ giữ P1.

Sau T22, chọn hướng theo workload. [T27](tickets/T27-prefix.md) ưu tiên khi người dùng lặp lại phần đầu dài và đổi phần cuối. [T26](tickets/T26-persistent.md) dành cho chi phí điều phối FFN còn lớn sau khi tối ưu lịch lệnh. Hai thử nghiệm độc lập và không chặn nghiệm thu bản text.

## Khi nào đổi hướng

| Dấu hiệu | Hành động |
|---|---|
| Compile gfx906 thành công nhưng launch thất bại | Giữ log từng lớp theo [T00](ROCM_MI50.md), tái hiện bằng probe build riêng cho từng stack trên card, đối chiếu host. Chưa tune kernel khi dot4 chưa khớp CPU. |
| FFN đã vượt ngân sách 20 hoặc 25 ms | Ưu tiên truy cập weight, unpack, giảm spill và chia sẻ activation. Chưa chi thời gian cho graph hay sampler nhằm đạt mốc đó. |
| GPU khớp CPU mô phỏng nhưng logits lệch dequant | Tách sai số W4A8 khỏi KV theo [bảng nghiệm thu](BENCHMARK.md). Chỉ thử dot2 cho projection gây lỗi. |
| Khoảng trống host giữa các launch | Đo T19 HIP Graph trước. Chỉ gộp thêm bước trong T26 khi có bằng chứng về chi phí còn lại và đồng bộ đúng. |
| Độ trễ tăng nhanh theo depth | So direct và split có tính merge. Xác định thời gian global trước khi đổi KV. Không suy tốc độ từ số byte cấp phát. |
| QG/Q không qua chất lượng hoặc chậm | Giữ P1 mặc định. Chỉ phát hành tùy chọn tiết kiệm đã qua chất lượng và có lợi về peak. |

## Chi phí cần kiểm soát

- T01 tách khỏi build và CI bắt buộc. T19 HIP Graph cần trace xác nhận khoảng trống launch. T23 speculative và T24 vision là nghiên cứu tiếp theo ngoài bản text. Không đưa drafter, projector hoặc backend phụ vào core mặc định.
- Dùng tỷ lệ thời gian f trên đường quyết định độ trễ và mức tăng riêng s. Dự báo S = 1/(1−f+f/s). Để tăng throughput 3% cần thu hồi ít nhất 2,91% thời gian. Chỉ áp dụng tiêu chí này cho tối ưu thêm, không bỏ qua chức năng cần cho bản độc lập.
- Sau mỗi thay đổi đo lại phép tương ứng, T15 nếu đổi block, T16 nếu đổi layout và T18/T20/T21 trước T22. Đo 8K trước, 32K/128K sau. Lưu kết quả âm và giữ bản native đã qua kiểm đúng nếu biến thể mới không đạt. Xem [benchmark](BENCHMARK.md) và [checklist](VERIFICATION_CHECKLIST.md).
