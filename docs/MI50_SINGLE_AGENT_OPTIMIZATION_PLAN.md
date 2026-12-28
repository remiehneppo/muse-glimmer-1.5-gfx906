# P14 · Single-agent inference trên MI50 32 GiB

[Profile 52 layer](results/mi50-layers-ab.md) và [benchmark](results/mi50-single-agent.md) cho thấy FFN chiếm 60,3% decode 32K, Global chiếm 58,4% prefill cuối 128K và verify chiếm 882/1118 ms trong một lần chạy DFlash. Công suất 176,8/178 W. Ưu tiên giảm đọc trọng số mỗi token và giải mã KV lặp.

| Phép đo | Mốc | Mục tiêu | Thử thách |
|---|---:|---:|---:|
| Prefill 32K tok/s |450|500|550|
| Prefill 128K toàn prompt (lịch sử) |278|320|360|
| Decode 32K tok/s |38,97|42|45|
| Decode 128K probe |32,71|36|40|
| Decode 1M probe |12,75|16|20|
| Speculative coding 32K / target |đo lại|1,5×|2,5×|
| TTFT sửa cuối 8K ms |97,77|≤100|≤70|

Đây là giả thuyết. Đo lại với prompt thật, tách probe KV tổng hợp. Triển khai 01 → 02 → 03 → 04 → 06 → 05 → 07 → 08. [Checklist](tickets/P14-single-agent-optimization.md).

Giữ mặc định. Bật riêng `--prompt-lookup`, `--draft-policy cost`, `--agent-checkpoints`. Lookup miss chuyển sang DFlash nếu có hoặc target. JSONL và metrics nội bộ giữ nguyên schema OpenAI bên ngoài.

Giữ SHA-256 Meta QAT, fixed byte-exact, greedy 100% cùng lịch. Kiểm SWA wrap, split, reject/all accept, EOS, stream, cancel và restore. Thay đổi thứ tự FP32 chỉ sau `--adaptive-split-k`, cần KL, PPL, top-1 và needle recall trước khi đổi mặc định. Wave64, zero spill, giữ nguyên xung/VBIOS/178 W, một GPU, một phiên. Chỉ giữ khi tăng ≥2% toàn tác vụ hoặc giảm ≥5% kernel kèm cải thiện toàn tác vụ lặp lại và hồi quy đối chứng ≤2%. Đo tổ hợp trực tiếp.

## Trạng thái sau `c722bf8`

[Probe speculative decode](results/mi50-p14-speculation.jsonl) phát hiện sai lệch greedy ở 256K. Đã chuyển xác minh DFlash-2 sang cùng lịch attention với target. [Báo cáo](results/mi50-p14.md) ghi riêng kết quả trước và sau sửa. Dùng `.venv/bin/python -m tools.probe_speculation` để kiểm tra nhanh hai mốc 128K và 256K.

Ma trận đầy đủ ở P14-01 đã dừng. P14-03 còn cần kiểm tra trên đầu ra ít lặp trước khi quyết định ưu tiên lookup trong hybrid. Giữ các tùy chọn P14 tắt mặc định.

## P14-01 · Benchmark coding agent (T1)

Cố định ID cho đọc repo, completion, sửa hàm, diff, JSON tool và nhiều lượt có tool result ở 8K, 32K, 64K, 128K. Đo target, DFlash adaptive và từng ứng viên. Chạy ba vòng ABBA ngắn, hai lần nạp đầy đủ mỗi cấu hình dài và probe 256K, 1M. Ghi TTFT, prefill, decode p50/p95, thời gian tác vụ, VRAM, W, token/J, KV reuse, trace 52 layer, VALU, HBM, VGPR, LDS và dispatch.

## P14-02 · Prompt lookup greedy (T2)

Lập chỉ mục CPU ≤128 MiB theo 4/8/16/32 ID đã commit, ưu tiên khớp dài nhất rồi gần nhất, kiểm ID thật và dựng lại mỗi request. Dùng block 4/8/16 gồm anchor và tối đa 3/7/15 draft. Dùng chung argmax, backup SWA, rollback, EOS, hủy và giới hạn context, không cấp KV mới. Kiểm greedy toàn chuỗi và streaming. Kỳ vọng 1,5–3× với code lặp, overhead ≤2% khi không lặp.

## P14-03 · Điều phối theo chi phí (T2)

Tính EMA α=0,25 của (lookup + draft + verify + commit + rollback) / số token phát theo nguồn, block và nhóm context. Chuyển khi rẻ hơn ≥5%, bypass 16 token sau hai chu kỳ chậm liên tiếp rồi thử lại. Giữ assistant KV và short-tail guard. So với DFlash adaptive trên coding hỗn hợp, mục tiêu tăng 5–20%.

## P14-04 · Checkpoint khi sửa prompt (T2)

Đo rewind hiện tại, thử checkpoint 512 token tại biên system, file, tool và assistant với 512/1024/2048 MiB. Chia sẻ Global Q4, lưu SWA, metadata và assistant. Chọn prefix ID dài nhất tương thích lịch, bỏ KV sau nhánh và fallback khi miss. Kiểm append, đổi nhánh, TTFT giảm ≥90% khi sửa 512 cuối và ≥70% khi sửa 4K cuối ở 32K.

## P14-05 · Global Q4 Wave64 (T1)

A sắp mã theo lane khi ghi, định danh layout riêng cho cache và graph. Giữ mã và scale/offset. B tách vòng đời QK/PV hướng tới ≤84 VGPR. C chia sẻ tile giải mã giữa hai nhóm wave. Đo ghi KV, attention, reduce, decode 32K/64K/128K/256K/1M. Mục tiêu giảm 15–30% attention từ 128K.

## P14-06 · Giải mã K/V một lần cho prefill (T1)

Thử FP16 cho v_dot2_f32_f16 với hai buffer 4K/8K/16K, dùng chung ≤64 MiB giữa 13 layer Global. Chỉ chạy adaptive với M≥128, context≥8K. So với LDS trực tiếp gồm chuẩn bị, đồng bộ và reduction. Đo mục tiêu giảm 15–25% Global prefill 128K.

## P14-07 · FFN và projection (T1)

Thử pipeline hai nhóm thanh ghi, xen tải Q4 với v_dot4_i32_i8, tối ưu Down riêng và fuse Gate/Up với đầu SwiGLU. Autotune M=4/8/16/128/256/512 theo output, K-group và A8 LDS. Đo sync, lệnh, VGPR và HBM. Đo mục tiêu giảm 3–8% FFN decode và 8–15% GEMM prefill.

## P14-08 · Tích hợp và lựa chọn cấu hình (T2)

Đo kết hợp lookup, DFlash, checkpoint và kernel đạt chuẩn. Chọn cấu hình theo context, công bố hướng dẫn, VRAM, kết quả và lý do loại từng biến thể. Chạy CTest, unittest, DAG, ISA và trace parity.
