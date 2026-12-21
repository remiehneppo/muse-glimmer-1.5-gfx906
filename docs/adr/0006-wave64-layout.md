# ADR 0006 · Layout trọng số và activation cho Wave64

**Quyết định nghiên cứu.** Thử layout trước khi cố định loader và kernel. Giữ nguyên GGUF UD, mã 4 bit, nhóm lượng tử và thứ tự logic của các hàng. Bắt buộc đo layout gốc và phương án 148 B. Chỉ dùng repack trong sản phẩm nếu có lợi sau khi tính cả prefill, decode và chi phí nạp.

**21/12/2026** — [Kiểm CPU](../VERIFICATION_CHECKLIST.md#layout-host) loại 160 B vì vượt ngưỡng khi làm tròn α, β. Giữ 192 B trong benchmark và 144 B gốc trong engine. Chờ số đo MI50.

## Bộ nhớ thường trú

Một tensor chỉ có một biểu diễn weight trên GPU cho cả M=1 và M>1. Loader chọn theo vai trò khi tạo lịch, không phân nhánh layout trong vòng dot. Đọc GGUF theo phần có giới hạn. Chuyển trực tiếp vào vùng cuối cùng, giải phóng staging khi xong. Không nhân đôi model để đổi chế độ.

| Tensor | Phương án đầu | Điều kiện mở rộng |
|---|---|---|
| Embedding | Q4_K gốc theo hàng | Giữ gather một hàng |
| Gate và Up | Ghép hai hàng cùng chỉ số, chung activation K03 | Đo riêng đổi thứ tự và fusion |
| Down | Ghép hai hàng kề nhau, K=19968 | So với thứ tự theo hàng khi M lớn |
| Q,K,V,G | Con trỏ riêng, dùng chung K03 | Chỉ ghép nhóm khi trace cho thấy có lợi, bảo toàn thứ tự head và yêu cầu logits cuối |
| Wo | Kiểm K=4096, đo padding riêng | Tránh áp dụng padding của FFN theo mặc định |
| LM head | GEMV gốc, tính đủ 202048 logits cho mỗi vị trí yêu cầu | Đo ghép hàng vocab, giữ quy tắc hòa ID |
| Norm | F32 gốc | Không lượng tử |

## Các mốc quyết định

1. [T08](../tickets/T08-repack.md) chốt phép ánh xạ, kiểm đảo byte và chuẩn số học. [T07](../tickets/T07-gemv.md) và [T20a](../tickets/T20-prefill.md) dùng cùng mẫu FFN, đo GEMV và GEMM trước khi chọn ứng viên cho T14/T16. Giữ layout gốc nếu chưa đủ bằng chứng.
2. T16 nạp bản ứng viên theo từng tensor hoặc cặp. T20b và T21 so với bản gốc trên toàn engine, T22 kiểm lại các cấu hình đã khóa. Loại layout đòi bản sao thứ hai, thiếu đường xử lý đuôi hoặc làm mất mức context bắt buộc. Không bắt buộc đưa mọi layout thử nghiệm vào binary phát hành.
3. [T25](../tickets/T25-converter.md) chỉ mở sau khi layout ổn định và có số đo chi phí khởi động. File native là cache có thể tái tạo, GGUF gốc vẫn là nguồn chuẩn.

**Đánh đổi.** 148 B tăng 2,78% byte FFN và bỏ giải mã trường 6 bit lúc chạy. 160/192 B gộp hệ số làm mất khả năng phục hồi metadata nói chung, chỉ dùng khảo sát. Không lưu INT8 thường trú trong đường chính. Mọi biến thể tuân theo [giới hạn độ chính xác](0002-q4k-w4a8.md).

[Hợp đồng K06](../KERNEL_SPEC.md) · [Chi phí](../RESEARCH.md#layout-ffn) · [Quy tắc chọn](../BENCHMARK.md#layout-ab)
