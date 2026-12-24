# P3b · Sinh token và đối chứng

[Bảng tiến độ](README.md) · [Kiến trúc](../ARCHITECTURE.md) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Có mốc target độc lập, tắt prefix cache và drafter. Dùng chung prompt, tokenizer và chế độ đo.

## P3b-01

**Final norm và LM head**

Phụ thuộc: P3a-09

- [ ] Chuẩn hóa cuối, A8, chiếu 202048 logits rồi áp multiplier và softcap.
- [ ] Prefill chỉ chiếu vị trí cuối khi được phép. Xuất đủ vị trí khi chấm PPL và verify.
- [ ] So logits cuối với hàng tương ứng của đường đầy đủ và fixture Meta.

## P3b-02

**Greedy GPU**

Phụ thuộc: P3b-01

- [ ] Gộp projection với argmax cục bộ sau softcap, giảm toàn cục và chỉ trả ID.
- [ ] Kiểm hòa giữa hai tile, toàn số âm và giá trị bão hòa. Khi hòa chọn ID nhỏ nhất.
- [ ] So từng ID với argmax logits đầy đủ. Đo byte D2H và thời gian chọn token.

## P3b-03

**Sampling GPU**

Phụ thuộc: P3b-01

- [ ] Giữ RNG trên GPU. Áp temperature, top-k và top-p theo cấu hình hỗ trợ. Dùng đủ logits khi cần.
- [ ] So tập ứng viên, xác suất chuẩn hóa và lựa chọn với cùng số ngẫu nhiên. Kiểm k=1, cấu hình sai và reset seed.
- [ ] Kiểm tái lập cùng seed, so phân phối trên nhiều mẫu với ngưỡng thống kê định trước và báo rõ mode chưa hỗ trợ.

## P3b-04

**CLI và vòng sinh**

Phụ thuộc: P0-03, P3b-02, P3b-03

- [x] Kiểm dừng EOS/EOT, giới hạn và prompt quá dài bằng callback trên host.
- [ ] Kết nối CLI text/ID với tokenizer và engine. Kiểm ID sai, prompt rỗng, reset và giới hạn context.
- [ ] So text và chuỗi ID tương ứng trên GPU, sinh nhiều lượt và kiểm mã thoát khi lỗi.

Bằng chứng: 24/12/2026 · [check_generation](../../tests/host.cpp) dùng callback giả, chưa chạy CLI.

## P3b-05

**Chất lượng và mốc hiệu năng**

Phụ thuộc: P3b-04

- [x] Kiểm NLL, tie và top-k của công cụ score bằng fixture tổng hợp.
- [ ] Chốt ngưỡng trước holdout. Chấm fixture thật, PPL, cosine, top-1/5 và vị trí lệch. Đánh giá code, tiếng Việt, tool call.
- [ ] So cùng ID với đối chứng theo kế hoạch. Lưu TTFT, prefill, decode, peak VRAM, token/J nếu có và p50/p95.

Bằng chứng: 24/12/2026 · [test_score](../../tests/test_score.py) kiểm 17 ID tổng hợp. Chưa chấm holdout.
