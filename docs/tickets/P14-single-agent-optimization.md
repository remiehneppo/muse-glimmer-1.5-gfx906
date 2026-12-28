# P14 · Tối ưu một coding agent trên MI50

[Kế hoạch](../MI50_SINGLE_AGENT_OPTIMIZATION_PLAN.md) · [Tiến độ](README.md) · [Kết quả và dữ liệu](../results/mi50-p14.md)

## P14-01

**Benchmark coding agent (T1)**

Phụ thuộc: P9-05, P10-07

- [x] Cố định ID cho đọc repo, completion, sửa hàm, diff, JSON tool và nhiều lượt có tool result ở 8K, 32K, 64K, 128K.
- [ ] Đo target, DFlash adaptive và từng ứng viên. Chạy ba vòng ABBA ngắn, hai lần nạp đầy đủ mỗi cấu hình dài và probe 256K, 1M.
- [ ] Ghi TTFT, prefill, decode p50/p95, thời gian tác vụ, VRAM, W, token/J, KV reuse, trace 52 layer, VALU, HBM, VGPR, LDS và dispatch.

Bằng chứng: `tools/p14_prompts.json`, `tests/test_p14.py` và [ABBA completion](../results/mi50-p14.md).

## P14-02

**Prompt lookup greedy (T2)**

Phụ thuộc: P14-01

- [x] Lập chỉ mục CPU ≤128 MiB theo 4/8/16/32 ID đã commit, ưu tiên khớp dài nhất rồi gần nhất, kiểm ID thật và dựng lại mỗi request.
- [ ] Dùng block 4/8/16 gồm anchor và tối đa 3/7/15 draft. Dùng chung argmax, backup SWA, rollback, EOS, hủy và giới hạn context, không cấp KV mới.
- [ ] Kiểm greedy toàn chuỗi và streaming. Kỳ vọng 1,5–3× với code lặp, overhead ≤2% khi không lặp.

Bằng chứng: `src/prompt_lookup.hpp`, `tests/prompt_lookup.cpp` và `Engine` trong `src/engine.hpp`. Chỉ mục tối đa 36 MiB.

## P14-03

**Điều phối theo chi phí (T2)**

Phụ thuộc: P14-02

- [x] Tính EMA α=0,25 của (lookup + draft + verify + commit + rollback) / số token phát theo nguồn, block và nhóm context.
- [ ] Chuyển khi rẻ hơn ≥5%, bypass 16 token sau hai chu kỳ chậm liên tiếp rồi thử lại. Giữ assistant KV và short-tail guard.
- [ ] So với DFlash adaptive trên coding hỗn hợp, mục tiêu tăng 5–20%.

Bằng chứng: `DraftCosts` trong `src/prompt_lookup.hpp` và đo thời gian từng chu kỳ trong `src/engine.hpp`. Khi bypass 16 bước, bỏ qua cả tra cứu CPU và cập nhật chỉ mục bù khi tiếp tục.

Bản sửa `c722bf8` khôi phục greedy parity cho DFlash-2. Trong [probe 128K và 256K](../results/mi50-p14.md), hybrid khớp cả 64 ID với target ở từng mốc. Chưa nghiệm thu trên coding hỗn hợp vì đầu ra chỉ có ba ID phân biệt.

## P14-04

**Checkpoint khi sửa prompt (T2)**

Phụ thuộc: P14-01, P3c-02

- [ ] Đo rewind hiện tại, thử checkpoint 512 token tại biên system, file, tool và assistant với 512/1024/2048 MiB.
- [ ] Chia sẻ Global Q4, lưu SWA, metadata và assistant. Chọn prefix ID dài nhất tương thích lịch, bỏ KV sau nhánh và fallback khi miss.
- [ ] Kiểm append, đổi nhánh, TTFT giảm ≥90% khi sửa 512 cuối và ≥70% khi sửa 4K cuối ở 32K.

Bằng chứng: [TTFT và đổi nhánh ở 32K](../results/mi50-p14.md). Đạt hai ngưỡng TTFT trong phép đo đơn, còn kiểm append và biên ngữ nghĩa.

## P14-05

**Global Q4 Wave64 (T1)**

Phụ thuộc: P14-01, P9-05

- [ ] A sắp mã theo lane khi ghi, định danh layout riêng cho cache và graph. Giữ mã và scale/offset.
- [ ] B tách vòng đời QK/PV hướng tới ≤84 VGPR. C chia sẻ tile giải mã giữa hai nhóm wave.
- [ ] Đo ghi KV, attention, reduce, decode 32K/64K/128K/256K/1M. Mục tiêu giảm 15–30% attention từ 128K.

Bằng chứng: [Gộp Split-K, thử nghiệm LDS và lịch 192/384](../results/mi50-p14.md). Kiểm tra riêng bằng `muse-attn --check-long-reduce`. Còn thiếu đánh giá toàn bộ các mốc và mục tiêu attention.

## P14-06

**Giải mã K/V một lần cho prefill (T1)**

Phụ thuộc: P14-01, P9-03

- [x] Thử FP16 cho v_dot2_f32_f16 với hai buffer 4K/8K/16K, dùng chung ≤64 MiB giữa 13 layer Global.
- [x] Chỉ chạy adaptive với M≥128, context≥8K. So với LDS trực tiếp gồm chuẩn bị, đồng bộ và reduction.
- [ ] Đo mục tiêu giảm 15–25% Global prefill 128K.

Bằng chứng: [Probe vùng 4K/8K/16K](../results/mi50-p14.md). Hai buffer dùng tối đa 32 MiB, chậm hơn đường trực tiếp.

## P14-07

**FFN và projection (T1)**

Phụ thuộc: P14-01, P12-01

- [ ] Thử pipeline hai nhóm thanh ghi, xen tải Q4 với v_dot4_i32_i8, tối ưu Down riêng và fuse Gate/Up với đầu SwiGLU.
- [ ] Autotune M=4/8/16/128/256/512 theo output, K-group và A8 LDS. Đo sync, lệnh, VGPR và HBM.
- [ ] Đo mục tiêu giảm 3–8% FFN decode và 8–15% GEMM prefill.

Bằng chứng: [Probe GEMV 128K và 256K](../results/mi50-p14.md). Đã thử tải trước một nhóm Q4 và giảm block M=1 xuống 64 luồng. Đã so thêm [tile 16, 64 và 128 hàng](../results/mi50-p14-panels.jsonl). Giữ kernel nền.

## P14-08

**Tích hợp và lựa chọn cấu hình (T2)**

Phụ thuộc: P14-03, P14-04, P14-05, P14-06, P14-07

- [ ] Đo kết hợp lookup, DFlash, checkpoint và kernel đạt chuẩn.
- [ ] Chọn cấu hình theo context, công bố hướng dẫn, VRAM, kết quả và lý do loại từng biến thể.
- [ ] Chạy CTest, unittest, DAG, ISA và trace parity.
