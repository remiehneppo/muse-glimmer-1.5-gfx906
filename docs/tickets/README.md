# Tiến độ triển khai

Mở tên giai đoạn để xem checklist hoặc chọn mã ở cột cuối để tới thẳng việc có thể làm. Các ô trong file giai đoạn là nguồn tiến độ. Bảng đếm số bước đã kiểm, không ước lượng phần trăm công sức. `P5`–`P7` là phần mở rộng tùy chọn đã kiểm; `P8`–`P21` là các giai đoạn tối ưu phần cứng MI50 ([lộ trình chi tiết](../MI50_OPTIMIZATION_ROADMAP.md)).

<!-- progress -->

| Giai đoạn | Ticket xong | Bước đã kiểm | Có thể tiếp tục |
|---|---:|---:|---|
| [P0 · Nguồn và thiết bị](P0-foundation.md) | 5/5 | 15/15 | — |
| [P1 · Converter và chuẩn CPU](P1-converter.md) | 8/8 | 24/24 | — |
| [P2a · Microbenchmark và GEMV](P2a-gemv.md) | 7/7 | 21/21 | — |
| [P2b · Autotuner và FFN](P2b-autotuner.md) | 7/7 | 21/21 | — |
| [P2c · Small-M và prefill](P2c-gemm.md) | 5/5 | 15/15 | — |
| [P3a · Graph target và attention](P3a-graph.md) | 9/9 | 27/27 | — |
| [P3b · Sinh token và đối chứng](P3b-generation.md) | 8/8 | 26/26 | — |
| [P3c · Phiên và điều phối](P3c-runtime.md) | 4/4 | 14/14 | — |
| [P4 · KV global và context dài](P4-kv-cache.md) | 5/5 | 15/15 | — |
| [P5 · DFlash-2 tùy chọn](P5-dflash.md) | 8/8 | 24/24 | — |
| [P6 · Persistent kernel có điều kiện](P6-persistent.md) | 1/2 | 3/6 | — |
| [P7 · LoRA tùy chọn cho target](P7-adapters.md) | 5/5 | 15/15 | — |
| [P8 · Tối ưu trần decode M=1 và LoRA đa-CU](P8-decode-and-lora.md) | 0/4 | 4/12 | [P8-01](P8-decode-and-lora.md#p8-01), [P8-02](P8-decode-and-lora.md#p8-02), [P8-04](P8-decode-and-lora.md#p8-04) |
| [P9 · Attention ngữ cảnh dài fdot2 và TileQ](P9-long-context-attention.md) | 3/8 | 12/25 | [P9-01](P9-long-context-attention.md#p9-01), [P9-06](P9-long-context-attention.md#p9-06), [P9-07](P9-long-context-attention.md#p9-07), [P9-08](P9-long-context-attention.md#p9-08) |
| [P10 · Đại tu DFlash-2 v2 và tích hợp serve](P10-dflash-v2.md) | 7/7 | 22/22 | — |
| [P11 · Cache KV tầng VRAM và batched decode](P11-vram-cache-and-batching.md) | 3/5 | 12/16 | [P11-04](P11-vram-cache-and-batching.md#p11-04) |
| [P12 · Occupancy GEMM và container v2](P12-gemm-occupancy-and-container-v2.md) | 2/4 | 6/12 | [P12-02](P12-gemm-occupancy-and-container-v2.md#p12-02) |
| [P13 · Quản lý điện năng 178W và xung nhịp MI50](P13-mi50-power-and-clocks.md) | 1/3 | 4/10 | [P13-02](P13-mi50-power-and-clocks.md#p13-02) |
| [P14 · Tối ưu một coding agent trên MI50](P14-single-agent-optimization.md) | 0/8 | 5/24 | [P14-01](P14-single-agent-optimization.md#p14-01) |
| [P16 · Prefill và decode ở context dài](P16-long-context.md) | 2/8 | 9/15 | [P16-01](P16-long-context.md#p16-01), [P16-03](P16-long-context.md#p16-03), [P16-04](P16-long-context.md#p16-04), [P16-05](P16-long-context.md#p16-05), [P16-06](P16-long-context.md#p16-06), [P16-07](P16-long-context.md#p16-07) |
| [P17 · Tối ưu prefill và decode context dài trên MI50](P17-long-context.md) | 8/8 | 21/21 | — |
| [P18 · Tối ưu độ trễ cho coding agent](P18-agent.md) | 8/8 | 16/16 | — |
| [P19 · Giảm thời gian chờ khi sửa prompt](P19-agent.md) | 2/6 | 4/12 | [P19-02](P19-agent.md#p19-02), [P19-03](P19-agent.md#p19-03) |
| [P20 · Sampling DFlash-2](P20-sampling.md) | 5/8 | 21/24 | [P20-05](P20-sampling.md#p20-05), [P20-06](P20-sampling.md#p20-06) |
| [P21 · Phục vụ ba phiên DFlash](P21-multi-request.md) | 7/8 | 23/25 | [P21-08](P21-multi-request.md#p21-08) |
| **Target P0–P4** | **58/58** | **178/178** | |
| **Tùy chọn P5–P7** | **14/15** | **42/45** | |
| **Tối ưu MI50 P8–P21** | **48/85** | **159/234** | |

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
