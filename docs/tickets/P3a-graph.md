# P3a · Graph target và attention

[Bảng tiến độ](README.md) · [Kiến trúc](../ARCHITECTURE.md) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Chạy đúng 52 lớp với KV FP16. Đối chiếu trace block 0–3, 48, 51 trước khi tối ưu toàn graph.

## P3a-01

**Bộ nhớ và workspace**

Phụ thuộc: P2c-05

- [x] Kiểm capacity, chunk và số slot SWA trên host.
- [ ] Tính offset căn chỉnh cho weight, KV, scratch và logits bằng số học kiểm tràn. Chỉ tái dùng buffer hết vòng đời.
- [ ] So dự toán với peak VRAM trên card, thử OOM trước và trong cấp phát, kiểm giải phóng sau lỗi.

Bằng chứng: 24/12/2026 · [Plan](../../src/plan.hpp) và [host test](../../tests/host.cpp) kiểm biên. Chưa có allocator target.

## P3a-02

**Khởi tạo và upload**

Phụ thuộc: P3a-01

- [ ] Nạp directory đã kiểm, cấp vùng thiết bị và upload theo layout.
- [ ] Đọc lại đầu/cuối mỗi vùng, đối chiếu checksum. Thử file thiếu và lỗi upload giữa chừng.
- [ ] Đo thời gian cold start, peak RSS/VRAM và kiểm tạo/hủy nhiều lần không rò bộ nhớ.

## P3a-03

**Embedding và norm**

Phụ thuộc: P3a-02, P2a-04

- [ ] Giải mã hàng embedding theo ID rồi chuẩn hóa. Áp centered norm đúng một lần.
- [ ] Kiểm ID đầu/cuối, ID sai, vector zero và epsilon thường/post-norm.
- [ ] Đối chiếu embedding, norm và đầu vào A8 của block 0 với fixture.

## P3a-04

**QKVG và QK norm**

Phụ thuộc: P3a-03

- [ ] Dùng chung A8 sau input norm. Tách Q/G 32 head, K/V 2 head, chiều 128.
- [ ] Kiểm thứ tự hàng, chuẩn hóa Q và K riêng, hệ số Q 3,87 đúng một lần.
- [ ] So bốn tensor trước và sau norm cho token đơn và chunk lẻ.

## P3a-05

**RoPE và NoPE**

Phụ thuộc: P3a-04

- [ ] Xoay Q/K half-split theo vị trí tuyệt đối ở local. Bỏ xoay ở 13 lớp global.
- [ ] Kiểm vị trí 0, 2047, 2048 và cuối capacity, block 2→3 và 50→51.
- [ ] So Q/K từng head với chuẩn, xác nhận global và V không bị xoay.

## P3a-06

**SWA và ring FP16**

Phụ thuộc: P3a-05

- [x] Kiểm hai span khi ghi trước chunk qua nhiều lần quay ring trên CPU.
- [ ] Ghi KV FP16 đúng slot, áp causal mask và cửa sổ 2048 theo từng query. So một và nhiều Q head mỗi tile.
- [ ] So GPU với decode từng token ở 2047–2049, sau hai vòng và chunk cuối lẻ. Kiểm không đọc token tương lai.

Bằng chứng: 24/12/2026 · [check_ring](../../tests/host.cpp) kiểm chỉ số tới 8193 token, chưa chạy attention GPU.

## P3a-07

**Global split-K và GQA**

Phụ thuộc: P3a-05

- [x] Kiểm phân đoạn global không hở hoặc lặp tới vị trí cuối 1M trên host.
- [ ] Gộp max, tổng mũ và tổng vector có trọng số qua nhiều đoạn. Dùng chung tile cho 1/2/4/8 Q head đúng KV head.
- [ ] So attention không chia đoạn ở context ngắn/dài, điểm cực trị và đoạn cuối thiếu. Ghi thời gian, LDS, VGPR, occupancy.

Bằng chứng: 24/12/2026 · [check_ranges](../../tests/host.cpp) kiểm phạm vi global. Chưa kiểm softmax GPU.

## P3a-08

**Gate và residual attention**

Phụ thuộc: P3a-06, P3a-07

- [ ] Nhân sigmoid(gate) với kết quả attention trước A8 và O.
- [ ] Kiểm gate âm/dương lớn, zero và residual khác 0. So trace trước O và sau post-norm.
- [ ] Đối chiếu cả block local và global, xác nhận thứ tự cộng residual.

## P3a-09

**Lịch 52 block**

Phụ thuộc: P3a-08, P2b-07

- [ ] Ghép attention và FFN, chạy nhóm 0–3 rồi toàn bộ 52 lớp. Ghi vị trí cache sau mỗi chunk.
- [ ] So fixture tại các điểm kiểm, truy nguyên lớp lệch đầu tiên. Kiểm prefill nhiều chunk so với từng token.
- [ ] Benchmark attention, FFN, block và graph. Ghi sai số, thời gian và bộ nhớ, kiểm trạng thái sau reset.
