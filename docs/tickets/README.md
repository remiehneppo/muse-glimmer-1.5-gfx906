# Tiến độ triển khai

Mở tên giai đoạn để xem checklist hoặc chọn mã ở cột cuối để tới thẳng việc có thể làm. Các ô trong file giai đoạn là nguồn tiến độ. Bảng đếm số bước đã kiểm, không ước lượng phần trăm công sức. P5 và P6 tính riêng.

<!-- progress -->

| Giai đoạn | Ticket xong | Bước đã kiểm | Có thể tiếp tục |
|---|---:|---:|---|
| [P0 · Nguồn và thiết bị](P0-foundation.md) | 2/5 | 6/15 | [P0-02](P0-foundation.md#p0-02) |
| [P1 · Converter và chuẩn CPU](P1-converter.md) | 0/8 | 7/24 | [P1-02](P1-converter.md#p1-02), [P1-03](P1-converter.md#p1-03), [P1-05](P1-converter.md#p1-05) |
| [P2a · Microbenchmark và GEMV](P2a-gemv.md) | 0/7 | 0/21 | [P2a-01](P2a-gemv.md#p2a-01) |
| [P2b · Autotuner và FFN](P2b-autotuner.md) | 0/7 | 0/21 | — |
| [P2c · Small-M và prefill](P2c-gemm.md) | 0/5 | 0/15 | — |
| [P3a · Graph target và attention](P3a-graph.md) | 0/9 | 3/27 | — |
| [P3b · Sinh token và đối chứng](P3b-generation.md) | 0/5 | 2/15 | — |
| [P3c · Phiên và điều phối](P3c-runtime.md) | 0/4 | 1/12 | — |
| [P4 · KV global và context dài](P4-kv-cache.md) | 0/5 | 0/15 | — |
| [P5 · DFlash-2 tùy chọn](P5-dflash.md) | 0/8 | 0/24 | — |
| [P6 · Persistent kernel có điều kiện](P6-persistent.md) | 0/2 | 0/6 | — |
| **Target P0–P4** | **2/55** | **19/165** | |
| **Tùy chọn P5–P6** | **0/10** | **0/30** | |

- [P0-05](P0-foundation.md#p0-05) · Máy build chưa có /dev/kfd. Cần MI50 32 GiB để dispatch.

- [P6-02](P6-persistent.md#p6-02) · Chỉ mở khi P6-01 xác nhận chi phí điều phối đủ lớn.

<!-- progress -->

## Cách cập nhật

1. Mỗi ticket có mã riêng, đầu việc, phụ thuộc và các bước triển khai, kiểm thử, nghiệm thu. Phụ thuộc là điều kiện để đóng ticket. Có thể kiểm trước một phần độc lập trên CPU. Các mã đã được chia lại từ bản 19 ticket ở commit `226d250`.
2. Sửa trực tiếp `- [ ]` thành `- [x]` cho bước đã kiểm. Ngay dưới checklist, thêm dòng `Bằng chứng: ...` ghi ngày, lệnh hoặc test, kết quả, revision và log khi có. Nêu rõ mức xác minh CPU, cross-compile, chạy GPU hay benchmark. Chỉ đánh dấu bước chạy GPU sau khi thử trên MI50.
3. Dùng dòng `Chờ: ...` cho trở ngại ngoài dependency và xóa khi giải quyết xong. Nếu một phép thử thất bại, mở lại bước tương ứng và những ticket đã đóng phụ thuộc vào nó. Ghi nguyên nhân tại ticket.
4. Chạy các lệnh dưới đây từ gốc repo. Chỉ phần giữa hai mốc HTML trong trang này được sinh tự động. Lưu thay đổi bảng cùng checklist.

~~~sh
python -m tools.progress
python -m tools.progress --phase P1
python -m tools.progress --write
python -m tools.progress --check
~~~

Lệnh đầu đọc trực tiếp các ô vừa lưu. Cột việc có thể tiếp tục dựa trên phụ thuộc đã đóng và dòng chờ do người triển khai ghi. Công cụ không tự dò thiết bị hoặc chạy test thay người triển khai. Dùng `watch -n 5 python -m tools.progress --phase P1` để theo dõi liên tục trên Linux. `--write` cập nhật bảng cho GitHub. `--check` báo lỗi nếu bảng cũ, mã sai định dạng hoặc trùng, thiếu dòng bằng chứng cho ticket có bước đã đánh dấu, phụ thuộc không xuất hiện trước ticket hoặc ticket đóng khi còn vướng.

## Quy ước nghiệm thu

- Đóng ticket khi mọi bước và mọi phụ thuộc đã hoàn tất, có bằng chứng và không còn dòng chờ. Kiểm bằng mắt nội dung log, công cụ chỉ kiểm cấu trúc.
- Dùng [kiến trúc](../ARCHITECTURE.md) làm chuẩn shape, dtype và số học. Giữ mã QAT, scale và offset của Meta. Không áp A8 của target lên assistant.
- Chạy [test hiện có](../BUILD.md) và ghi lệnh mới khi triển khai. Trước khi tuning, chốt ngưỡng số học và hiệu năng theo [kế hoạch đo](../IMPLEMENTATION_PLAN.md). Báo riêng thất bại, chưa đo và không áp dụng.
