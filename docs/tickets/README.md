# Ticket triển khai

Mỗi hàng là một ticket. Dấu ✓ chỉ dùng khi có bằng chứng cho đủ tiêu chí của hàng đó. [Kế hoạch và quy trình đo](../IMPLEMENTATION_PLAN.md) · [Lệnh kiểm tra](../BUILD.md)

| ID | Trạng thái | Phụ thuộc | Việc cần làm và điều kiện nghiệm thu |
|---|---|---|---|
| P0-01 | ✓ | — | Kiểm 3 header text, số bộ W4, dtype và shape metadata, đảo layout và đối chiếu projection trên mẫu 64 hàng |
| P0-02 | Tiếp theo | P0-01 | Kiểm hash đủ ba shard, index, config, generation config, tokenizer và template. Khớp danh sách tên, shape, offset và chiều dài theo kiến trúc. Lưu manifest có revision và mẫu ID hội thoại |
| P0-03 | Chờ MI50 | — | Chạy probe trên card 32 GiB. Xác minh PCI, gfx906, 60 CU, Wave64, add/dot, copy, đọc HBM và thời gian launch. Lưu log và cấu hình ROCm |
| P1-01 | Đang làm | P0-01 | Hoàn thiện chuẩn CPU. Đối chiếu A8 RTNE kể cả zero, tie, clipping và scale nhỏ. Kiểm từng projection, FFN và block 0–3 với dữ liệu thật sau P0-02 |
| P1-02 | Chưa làm | P0-02 | Converter streaming cho 418 ma trận và 209 norm. Đảo gộp QKVG, gate/up, so mọi mã và bit metadata. Loader từ chối sai hash, version, vùng chồng lấn, file cắt ngắn và tràn số |
| P1-03 | Chưa làm | P1-01, P1-02 | Tạo fixture 52 block, tách graph BF16 của Meta và chuẩn tích lũy nhóm. Ghi ID, activation, KV, residual, logits, NLL, revision và mode |
| P2-01 | Chưa làm | P0-03, P1-01 | HIP RMSNorm, A8 và tổng nhóm. So mã, scale, tổng với CPU trên K=4096/6656/19968. Kiểm reduction nhiều wave |
| P2-02 | Chưa làm | P2-01, P1-02 | GEMV, small-M và GEMM. So hai cách chia lane trên M=1/4/8/16/64 và chunk lẻ. Kiểm dot4, VGPR, spill, sai số và thời gian gồm quant. Chọn layout, khóa version và chạy lại round-trip |
| P3-01 | Chưa làm | P1-03, P2-02 | Attention SWA/global, RoPE, gate, FFN và KV FP16. So trace tại block 0–3, 48, 51, biên 2047–2049 và hai lần quay ring. So prefill nhiều chunk với decode từng token |
| P3-02 | Chưa làm | P3-01 | Loader GPU, dự toán VRAM, CLI ID/text và greedy. Kiểm OOM, reset, EOS/EOT, softcap, logits và sinh liên tiếp 52 block. Đo đối chứng và chất lượng theo kế hoạch |
| P4-01 | Chưa làm | P3-02 | Q4 global nhóm 32. Kiểm scale, offset, vị trí ghi K/V và sai số attention. Đo truy hồi, PPL, VRAM và tốc độ ở 8K/128K/512K/1M trong khả năng card |
| P5-01 | Tùy chọn | P3-02, P4-01 | Nạp assistant riêng, đối chiếu W4A16 trước. Kiểm tap, conv, selector, rollback qua biên ring và greedy trùng target. So block 16/8, token chấp nhận, chi phí draft/verify và tok/s toàn chu kỳ |
| P6-01 | Có điều kiện | P3-02 | Nếu profiling hoặc chất lượng cho thấy cần đổi lưới, xác minh nguồn BF16 trước quant. Thử W4 đối xứng hoặc mixed precision, so holdout và chi phí với Meta W4A8 |

## Bằng chứng ngày 24/12/2026

- **P0-01** · [check_meta](../../tools/check_meta.py) đọc 1463 tensor từ header và kiểm 418 bộ W4. Mẫu 64 hàng đầu của FFN gate lớp 0 khớp 425.984 mã. Với 8 vector tổng hợp seed 906, sai số L2 tương đối 1,05 × 10⁻⁷ so với phép nhân FP64 dùng cùng A8. Chưa đọc toàn payload.
- **P0-03** · Build HIP Release và kiểm ISA của 6 kernel probe qua trên gfx906, Wave64, dot4 và dot2. Máy build thiếu `/dev/kfd`, chưa dispatch.
- **P1-01** · [Test CPU](../../tests/test_quant.py) kiểm nibble, scale theo token, zero, tie, clipping với scale subnormal và phép chiếu nhiều nhóm. [Host test](../../tests/host.cpp) kiểm chỉ số attention, giới hạn prompt và điều kiện dừng. [Scoring](../../tests/test_score.py) kiểm NLL và top-k trên dữ liệu tổng hợp.
