# Tiến độ triển khai

Mở tên giai đoạn để xem checklist hoặc chọn mã ở cột cuối để tới thẳng việc có thể làm. Các ô trong file giai đoạn là nguồn tiến độ. Bảng đếm số bước đã kiểm, không ước lượng phần trăm công sức. `P5`–`P7` là phần mở rộng tùy chọn đã kiểm; `P8`–`P13` là 6 trụ cột tối ưu phần cứng MI50 ([lộ trình chi tiết](../MI50_OPTIMIZATION_ROADMAP.md)).

<!-- progress -->

| Giai đoạn | Ticket xong | Bước đã kiểm | Có thể tiếp tục |
|---|---:|---:|---|
| [P0 · Nguồn và thiết bị](P0-foundation.md) | 5/5 | 15/15 | — |
| [P1 · Converter và chuẩn CPU](P1-converter.md) | 8/8 | 24/24 | — |
| [P2a · Microbenchmark và GEMV](P2a-gemv.md) | 7/7 | 21/21 | — |
| [P2b · Autotuner và FFN](P2b-autotuner.md) | 7/7 | 21/21 | — |
| [P2c · Small-M và prefill](P2c-gemm.md) | 5/5 | 15/15 | — |
| [P3a · Graph target và attention](P3a-graph.md) | 9/9 | 27/27 | — |
| [P3b · Sinh token và đối chứng](P3b-generation.md) | 5/5 | 15/15 | — |
| [P3c · Phiên và điều phối](P3c-runtime.md) | 4/4 | 12/12 | — |
| [P4 · KV global và context dài](P4-kv-cache.md) | 5/5 | 15/15 | — |
| [P5 · DFlash-2 tùy chọn](P5-dflash.md) | 8/8 | 24/24 | — |
| [P6 · Persistent kernel có điều kiện](P6-persistent.md) | 1/2 | 3/6 | — |
| [P7 · LoRA tùy chọn cho target](P7-adapters.md) | 5/5 | 15/15 | — |
| [P8 · Tối ưu trần decode M=1 và LoRA đa-CU](P8-decode-and-lora.md) | 0/4 | 2/12 | [P8-01](P8-decode-and-lora.md#p8-01), [P8-02](P8-decode-and-lora.md#p8-02), [P8-04](P8-decode-and-lora.md#p8-04) |
| [P9 · Attention ngữ cảnh dài fdot2 và TileQ](P9-long-context-attention.md) | 1/8 | 6/24 | [P9-01](P9-long-context-attention.md#p9-01), [P9-03](P9-long-context-attention.md#p9-03), [P9-04](P9-long-context-attention.md#p9-04), [P9-06](P9-long-context-attention.md#p9-06), [P9-07](P9-long-context-attention.md#p9-07), [P9-08](P9-long-context-attention.md#p9-08) |
| [P10 · Đại tu DFlash-2 v2 và tích hợp serve](P10-dflash-v2.md) | 0/5 | 0/15 | [P10-01](P10-dflash-v2.md#p10-01), [P10-02](P10-dflash-v2.md#p10-02) |
| [P11 · Cache KV tầng VRAM và batched decode](P11-vram-cache-and-batching.md) | 0/5 | 0/15 | [P11-01](P11-vram-cache-and-batching.md#p11-01) |
| [P12 · Occupancy GEMM và container v2](P12-gemm-occupancy-and-container-v2.md) | 0/4 | 0/12 | [P12-01](P12-gemm-occupancy-and-container-v2.md#p12-01), [P12-02](P12-gemm-occupancy-and-container-v2.md#p12-02), [P12-04](P12-gemm-occupancy-and-container-v2.md#p12-04) |
| [P13 · Quản lý điện năng 178W và xung nhịp MI50](P13-mi50-power-and-clocks.md) | 0/3 | 0/9 | [P13-01](P13-mi50-power-and-clocks.md#p13-01) |
| **Target P0–P4** | **55/55** | **165/165** | |
| **Tùy chọn P5–P7** | **14/15** | **42/45** | |
| **Tối ưu MI50 P8–P13** | **1/29** | **8/87** | |

- [P6-02](P6-persistent.md#p6-02) · Dừng theo kết quả P6-01 (chi phí điều phối < 9% / ~2,8 ms; ưu tiên P5 DFlash-2).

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
