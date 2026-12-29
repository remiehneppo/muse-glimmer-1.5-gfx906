# P16 · Prefill và decode ở context dài

[Kết quả và giới hạn phép đo](../results/mi50-p16.md) · [Nền P15](../results/mi50-p15.md)

## P16-00

**Đối chứng và công cụ đo (T1)**

Phụ thuộc: —

- [x] Lưu binary P15, ghi SHA-256, lịch, ID prompt, TTFT, VRAM, probe và lượt append.

Bằng chứng: `tools/bench_longctx.py`, `tools/bench_probe_ab.py`, `tests/test_longctx.py`.

## P16-01

**Global Q4 prefill (T2)**

Phụ thuộc: P16-00

- [x] Đo cách nạp trọn word, layout LDS và tile biên tại 32K và 128K.
- [ ] Đạt mục tiêu giảm ít nhất 10% trên kernel bằng lịch QK/PV mới hoặc softmax nhóm có kiểm định.

Bằng chứng: [FA2](../results/mi50-p16.md#fa2).

## P16-02

**Decode Global Q4 (T2)**

Phụ thuộc: P16-00

- [x] Đo ba vòng ABBA ở 128K và 256K, tách partial và reduction, so sánh shift 7–9 tới 1M.
- [x] Kiểm tra bất biến giữa verify và decode cho cả ba shift.

Bằng chứng: [FA2](../results/mi50-p16.md#fa2), `muse-attn --check-invariant`.

## P16-03

**GEMM repack (T2)**

Phụ thuộc: P16-00

- [x] Đo 32×64 và 64×64 trên bốn projection, M từ 128 tới 1024. Loại cấu hình spill.
- [ ] Tìm lịch cải thiện ít nhất 5% trước khi đổi dispatch.

Bằng chứng: [GEMM](../results/mi50-p16.md#gemm), `muse-gemm --bench-interleaved`.

## P16-04

**Speculative decoding (T2)**

Phụ thuộc: P16-02

- [x] So sánh verify M=4/8/16, tách bucket chi phí ở 256K và 512K.
- [ ] Đo ABBA hybrid và kiểm tra greedy trên hội thoại, code và tool calling không lặp.

Bằng chứng: [Verify](../results/mi50-p16.md#verify), `tests/prompt_lookup.cpp`.

## P16-05

**Sparse prefill thử nghiệm (T3)**

Phụ thuộc: P16-00

- [x] Tái sử dụng summary theo layer, hỗ trợ nhóm 1/2/4 và K tới 256, kiểm tra CPU và causal.
- [ ] Kiểm định K trên văn bản thật, thử K thích ứng và fallback dense. Chỉ xem xét sparse decode sau khi đạt chất lượng.

Bằng chứng: `muse-attn --check-sparse`, `tools/eval_attention_quality.py`.

## P16-06

**Cache và gateway (T2)**

Phụ thuộc: P16-00

- [x] Tách thời gian mã hóa JSON, ghi pipe, TTFT và tái sử dụng prefix khi append.
- [ ] Đo chi phí restore RAM và tính lại suffix theo độ dài để quyết định chính sách.

Bằng chứng: `tools/bench_agent.py`, [đo append](../results/mi50-p16.md#cache).

## P16-07

**Kiểm định tích hợp (T2)**

Phụ thuộc: P16-02

- [x] So sánh trace fixed với P15, kiểm tra Wave64 và zero spill.
- [ ] Chạy ma trận nạp đủ prompt, phân phối và needle đa miền tới 256K trước khi đổi mặc định.

Bằng chứng: [Kiểm định](../results/mi50-p16.md#kiểm-định).
