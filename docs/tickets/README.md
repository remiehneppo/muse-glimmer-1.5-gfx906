# Ticket triển khai

Mỗi hàng là một ticket. Cột phụ thuộc ghi điều kiện nghiệm thu. Có thể thử nghiệm độc lập trước khi đủ dữ liệu. Dấu ✓ chỉ dùng khi có bằng chứng cho đủ tiêu chí của hàng đó. [Kế hoạch và quy trình đo](../IMPLEMENTATION_PLAN.md) · [Thiết kế và tham số thử](../ARCHITECTURE.md) · [Lệnh kiểm tra](../BUILD.md)

| ID | Trạng thái | Phụ thuộc | Việc cần làm và điều kiện nghiệm thu |
|---|---|---|---|
| P0-01 | ✓ | — | Kiểm 3 header text, số bộ W4, dtype và shape metadata, đảo layout và đối chiếu projection trên mẫu 64 hàng |
| P0-02 | Tiếp theo | P0-01 | Kiểm hash đủ ba shard, index, config, generation config, tokenizer và template. Khớp danh sách tên, shape, offset và chiều dài theo kiến trúc. Lưu manifest có revision và mẫu ID hội thoại |
| P0-03 | Chờ MI50 | — | Chạy probe trên card 32 GiB. Xác minh PCI, gfx906, 60 CU, Wave64, add/dot, copy, đọc HBM và thời gian launch. Lưu log và cấu hình ROCm |
| P1-01 | Đang làm | P0-02 | Hoàn thiện chuẩn CPU. Đối chiếu A8 RTNE kể cả zero, tie, clipping và scale nhỏ. Kiểm từng projection, FFN và block 0–3 với dữ liệu thật sau P0-02 |
| P1-02 | Chưa làm | P0-02 | Converter streaming cho 418 ma trận và 209 norm. Lưu mã layout từng tensor, kiểm đảo từng biến thể kể cả gate/up theo cặp. Đảo gộp QKVG, gate/up, so mọi mã và bit metadata. Loader từ chối sai hash, version, vùng chồng lấn, file cắt ngắn và tràn số |
| P1-03 | Chưa làm | P1-01, P1-02 | Tạo fixture 52 block, tách graph BF16 của Meta và chuẩn tích lũy nhóm. Ghi ID, activation, KV, residual, logits, NLL, revision và mode |
| P2a-01 | Chưa làm | P0-03, P1-01 | Khởi tạo muse-bench với probe, unpack, A8 và GEMV tham chiếu. Xuất JSON, kiểm kết quả trước khi đo. Test phát hiện sai số, thiếu mốc và hồi quy thời gian bằng dữ liệu giả lập |
| P2a-02 | Chưa làm | P2a-01, P1-02 | HIP RMSNorm + A8 + tổng nhóm và GEMV M=1. So RTNE, scale, tổng, dot4 và output với CPU ở K=4096/6656/19968. Kiểm biên giữa các wave |
| P2b-01 | Chưa làm | P2a-02 | Autotuner theo shape. So reduction từng nhóm với cuối hàng, chuyên biệt hóa 5 shape và thử layout cho từng loại phép toán. Lưu profile, đo tài nguyên và kiểm fallback khi đổi compiler, layout hoặc thiếu profile |
| P2b-02 | Chưa làm | P2b-01 | So FFN tách kernel với từng bước fusion gate/up, SwiGLU, amax, down và post-norm. So trace, byte trung gian, số launch và tổng latency gồm A8 |
| P2c-01 | Chưa làm | P2b-02 | Thêm small-M và GEMM prefill vào autotuner. Đo M=1/2/4/8/15/16/17/32/64 và chunk lẻ. Kiểm dispatch, giới hạn VRAM cho layout bổ sung, khóa version và đảo toàn file |
| P3a-01 | Chưa làm | P1-03, P2c-01 | Loader GPU, workspace và graph 52 block KV FP16. Kiểm OOM, RoPE, gate, trace block 0–3, 48, 51, biên 2047–2049 và hai vòng ring. So chunk với từng token |
| P3a-02 | Chưa làm | P3a-01 | So 1/2/4/8 Q head dùng chung tile KV, SWA và global chia đoạn. Kiểm mask, merge softmax và sai số. Đo attention, FFN, block, LDS và VGPR |
| P3b-01 | Chưa làm | P3a-02 | CLI ID/text, LM head vị trí cuối, greedy và sampling GPU. So argmax khi hòa, softcap, top-k, seed, EOS/EOT và reset với đường đủ logits. Ghi mốc chất lượng, prefill, decode và VRAM |
| P3c-01 | Chưa làm | P3b-01 | Prefix cache cùng phiên. So logits với chạy lại từ đầu khi nối, trùng, rút ngắn, phân nhánh, qua vòng SWA hoặc đổi mode. Kiểm token chưa ghi KV. Đo TTFT và số ID xử lý lại |
| P3c-02 | Chưa làm | P3c-01 | Kiểm một stream, workspace cấp trước, không đồng bộ CPU theo lớp. Đo khoảng trống giữa launch. Nếu thử HIP Graphs, so đầu ra, p50/p95 và fallback khi đổi shape hoặc buffer |
| P4-01 | Chưa làm | P3c-02 | Q4 global nhóm 32. Kiểm scale, offset, vị trí K/V, tái dùng tile giải mã và prefix cache. So FP16 về truy hồi, PPL, VRAM và tốc độ ở 8K/128K/512K/1M trong khả năng card |
| P5-01 | Tùy chọn | P4-01 | Kiểm hash và trường target của assistant. Đảo repack 36 ma trận, so bit mã, scale, offset và 45 tensor BF16. Nạp riêng, giữ activation và KV BF16. Kiểm tap, conv, selector, rollback qua biên ring và greedy trùng target. So block 16/8, token chấp nhận, chi phí draft/verify và tok/s toàn chu kỳ |
| P6-01 | Tùy chọn | P3c-02 | Chỉ mở nếu profiling cho thấy chi phí điều phối còn đáng kể. So persistent kernel với đường nhanh nhất đã kiểm, gồm đúng kết quả, an toàn đồng bộ, occupancy, p50/p95 và tốc độ toàn bước |

## Bằng chứng ngày 24/12/2026

- **P0-01** · [check_meta](../../tools/check_meta.py) đọc 1463 tensor từ header và kiểm 418 bộ W4. Mẫu 64 hàng đầu của FFN gate lớp 0 khớp 425.984 mã. Với 8 vector tổng hợp seed 906, sai số L2 tương đối 1,05 × 10⁻⁷ so với phép nhân FP64 dùng cùng A8. Chưa đọc toàn payload.
- **P0-03** · Build HIP Release và kiểm ISA của 6 kernel probe qua trên gfx906, Wave64, dot4 và dot2. Máy build thiếu `/dev/kfd`, chưa dispatch.
- **P1-01** · [Test CPU](../../tests/test_quant.py) kiểm nibble, scale theo token, zero, tie, clipping với scale subnormal và phép chiếu nhiều nhóm. [Host test](../../tests/host.cpp) kiểm chỉ số attention, giới hạn prompt và điều kiện dừng. [Scoring](../../tests/test_score.py) kiểm NLL và top-k trên dữ liệu tổng hợp.
