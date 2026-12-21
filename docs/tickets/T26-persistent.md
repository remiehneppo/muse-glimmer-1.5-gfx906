# T26 — Persistent kernel cho FFN

TODO · Tùy chọn · Phụ thuộc [T22](T22-tuning.md)

## Thực hiện

Mở khi trace cho thấy chi phí điều phối tile hoặc launch còn đáng kể. Chọn một shape Gate/Up hoặc Down và một chế độ M đã đo. Ghim layout, K03, K04, KV và thứ tự tích lũy theo T22.

1. Nếu nghẽn trong GEMM, thử số workgroup cố định theo tài nguyên thực, mỗi nhóm duyệt nhiều tile độc lập theo bước bằng kích thước grid. Đối chiếu với một nhóm mỗi tile. Kiểm tile cuối, số tile ít hơn số nhóm và trường hợp không chia hết. Đường này vẫn là một launch cho mỗi GEMM.
2. Nếu nghẽn giữa các launch, đo eager và [T19](T19-graph.md) trước nếu capture khả dụng. Chỉ thử gộp các bước có dữ liệu cục bộ trong một workgroup. Với phụ thuộc liên nhóm, giữ ranh giới launch trừ khi đã xác minh cooperative launch và giới hạn grid đồng trú trên đúng stack. Không dùng vòng chờ tự chế giữa các nhóm.
3. Chạy [A/B](../BENCHMARK.md#schedule-ab) trên shape rồi toàn engine. Ghi SKIPPED kèm bằng chứng nếu không có nút thắt phù hợp. Không thay lịch 52 block mặc định khi chưa có số đo đầu cuối.

## Nghiệm thu

- [ ] Mỗi tile được ghi đúng một lần. Kết quả khớp mốc T22, qua test đuôi, reset và chạy lặp. Báo chi phí trong kernel và giữa các launch riêng.
- [ ] Lưu lệnh, manifest, log và kết quả T26 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
