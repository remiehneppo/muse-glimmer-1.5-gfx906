# Tiến độ triển khai

TODO → ACTIVE → VERIFIED. Ghi BLOCKED khi thiếu điều kiện. Ticket tùy chọn có thể SKIPPED kèm lý do. T08 khảo sát layout trước T07. T20a đối chiếu GEMM với GEMV để chọn layout trước T14/T16. T20b chốt FP16, sau đó T21 so QG và Q. T22 khóa manifest trước khi mở holdout rồi xác nhận P1 và các chế độ đã chọn. Không dùng T01 thay chuẩn CPU.

[Nhật ký triển khai](../PROGRESS.md) · [Bản thử nghiệm](../BUILD.md) có thể triển khai ngoại tuyến. ACTIVE gồm cả phần chỉ mới biên dịch. [Checklist](../VERIFICATION_CHECKLIST.md#offline) ghi rõ mức kiểm chứng.

| ID | Công việc | Phụ thuộc | Phạm vi | Trạng thái |
|---|---|---|---|---|
| [T00](T00-environment.md) | Kiểm kê môi trường | — | Chính | ACTIVE |
| [T03](T03-fixtures.md) | Chuẩn CPU độc lập và tokenizer | — | Chính | ACTIVE |
| [T02](T02-bandwidth.md) | K01 HBM và ISA | [T00](T00-environment.md) | Chính | ACTIVE |
| [T04](T04-q4k.md) | K02 Giải mã Q4_K | [T02](T02-bandwidth.md), [T03](T03-fixtures.md) | Chính | ACTIVE |
| [T05](T05-q8.md) | K03 Lượng tử activation | [T02](T02-bandwidth.md), [T03](T03-fixtures.md) | Chính | ACTIVE |
| [T06](T06-dot.md) | K04 Dot W4A8 | [T04](T04-q4k.md), [T05](T05-q8.md) | Chính | ACTIVE |
| [T08](T08-repack.md) | K06 · Layout Wave64 trước GEMV và GEMM | [T06](T06-dot.md) | Chính | ACTIVE |
| [T07](T07-gemv.md) | K05 GEMV Wave64 | [T08](T08-repack.md) | Chính | ACTIVE |
| [T09](T09-norm.md) | K07 Embedding và norm | [T04](T04-q4k.md) | Chính | ACTIVE |
| [T16](T16-runtime.md) | Loader cố định và bộ nhớ | [T00](T00-environment.md), [T03](T03-fixtures.md), [T20a](T20-prefill.md#t20a) | Chính | ACTIVE |
| [T10](T10-qkvg.md) | K08 và K09 Chuẩn bị attention | [T07](T07-gemv.md), [T09](T09-norm.md) | Chính | ACTIVE |
| [T11](T11-local.md) | K10 Local GQA | [T10](T10-qkvg.md) | Chính | ACTIVE |
| [T12](T12-global.md) | K11 Global GQA | [T10](T10-qkvg.md) | Chính | ACTIVE |
| [T13](T13-gate.md) | K12 Attention output | [T11](T11-local.md), [T12](T12-global.md) | Chính | ACTIVE |
| [T14](T14-ffn.md) | K13 và K14 SwiGLU | [T09](T09-norm.md), [T20a](T20-prefill.md#t20a) | Chính | ACTIVE |
| [T15](T15-block.md) | Ghép và kiểm nhóm bốn block | [T13](T13-gate.md), [T14](T14-ffn.md), [T16](T16-runtime.md) | Chính | ACTIVE |
| [T17](T17-sampling.md) | K15 và K16 LM Head | [T07](T07-gemv.md), [T09](T09-norm.md) | Chính | ACTIVE |
| [T18](T18-cli.md) | CLI text độc lập | [T15](T15-block.md), [T17](T17-sampling.md) | Chính | ACTIVE |
| [T20](T20-prefill.md) | K17 và K18 · Tối ưu prefill và TTFT | a sau [T07](T07-gemv.md), b sau a và [T18](T18-cli.md) | Chính | ACTIVE |
| [T21](T21-long-context.md) | K19 · KV Q8_0 và FP16 | [T20](T20-prefill.md) | Chính | ACTIVE |
| [T22](T22-tuning.md) | Chốt cấu hình và holdout | [T20](T20-prefill.md), [T21](T21-long-context.md) | Chính | TODO |
| [T01](T01-baseline.md) | Đối chứng ngoài tùy chọn | [T00](T00-environment.md), [T03](T03-fixtures.md) | Tùy chọn | TODO |
| [T19](T19-graph.md) | HIP Graph | [T18](T18-cli.md) | Tùy chọn | TODO |
| [T23](T23-speculative.md) | K20 Xác minh nhiều token | [T22](T22-tuning.md) | Tùy chọn | TODO |
| [T24](T24-multimodal.md) | K21 Vision | [T22](T22-tuning.md) | Tùy chọn | TODO |
| [T25](T25-converter.md) | Cache trọng số native ngoại tuyến | [T22](T22-tuning.md) | Tùy chọn | TODO |
| [T26](T26-persistent.md) | Persistent kernel cho FFN | [T22](T22-tuning.md) | Tùy chọn | TODO |
| [T27](T27-prefix.md) | Tái sử dụng một prefix cố định trong phiên | [T22](T22-tuning.md) | Tùy chọn | TODO |
