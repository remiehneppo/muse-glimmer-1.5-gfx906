# P5 · DFlash-2 tùy chọn

[Bảng tiến độ](README.md) · [Kiến trúc](../ARCHITECTURE.md) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Giữ target chạy độc lập. Chỉ bật drafter khi greedy khớp target và tăng tốc toàn chu kỳ. Sampling speculative cần phép xác minh phân phối riêng.

## P5-01

**Artifact assistant**

Phụ thuộc: P4-05

- [ ] Xác minh revision, hash, trường target, vocab, số lớp và tap với config target.
- [ ] Repack riêng 36 ma trận và giữ 45 tensor BF16. Không thay activation hay KV bằng A8.
- [ ] Đảo byte và so toàn bộ với nguồn. Từ chối assistant sai target, kiểm vẫn chạy khi không nạp assistant.

## P5-02

**Projection W4A16**

Phụ thuộc: P5-01

- [ ] Xây chuẩn BF16 cho activation × W4, chỉ rõ điểm cast và kiểu tích lũy.
- [ ] Viết kernel HIP bảo toàn ngữ nghĩa BF16, không giả định phần cứng hỗ trợ trực tiếp.
- [ ] So từng shape với chuẩn và đo độ trễ, tài nguyên và chi phí chuyển kiểu.

## P5-03

**Tap và context buffer**

Phụ thuộc: P5-02

- [ ] Lấy hidden states đúng vị trí tap 1/13/25/37/49 và thứ tự tham chiếu.
- [ ] Ghép, chiếu và chuẩn hóa context. Chỉ commit trạng thái được chấp nhận.
- [ ] So trace từng tap, thử reset, đoạn ngắn và biên SWA. Loại dữ liệu của token bị từ chối.

## P5-04

**Dynamic convolution**

Phụ thuộc: P5-03

- [ ] Xác minh vị trí và thứ tự convolution hai tap theo tham chiếu assistant.
- [ ] Kiểm token đầu, token trước block và trạng thái khi hủy draft.
- [ ] So từng đầu ra với chuẩn BF16 ở biên block và sau reset.

## P5-05

**Graph drafter**

Phụ thuộc: P5-04

- [ ] Dựng anchor, mask, attention và FFN năm lớp theo config. Dùng đúng mask drafter.
- [ ] Kiểm KV BF16, cửa sổ, LM head và quy tắc logits riêng của assistant.
- [ ] So trace từng lớp và logits block 16 trước khi thử block 8.

## P5-06

**Chọn ứng viên**

Phụ thuộc: P5-05

- [ ] Trích top-16 theo vị trí. Đối chiếu codebook, projection và hàm chấm điểm với chuẩn Meta.
- [ ] Kiểm chỉ số token, hòa điểm và đường đi bằng vét cạn trên ví dụ nhỏ.
- [ ] So cả chuỗi đề xuất, latency selector và bộ nhớ tạm cho block 16/8.

## P5-07

**Verify và rollback**

Phụ thuộc: P5-06

- [ ] Target trả đủ logits verify. Tách KV tạm với phần đã commit, gồm cả tap và trạng thái conv.
- [ ] Thử từ chối ngay, ở giữa, nhận hết, EOS, hết context và rollback qua biên ring.
- [ ] So từng ID greedy và KV sau bước tiếp theo với target độc lập. Không bật sampling speculative khi chưa kiểm phân phối.

## P5-08

**Đo lợi ích DFlash-2**

Phụ thuộc: P5-07

- [ ] Giữ cùng prompt, KV, prefix và giới hạn sinh. Đo target đơn và block 16/8.
- [ ] Ghi số đề xuất, tỷ lệ nhận, số token xuất mỗi chu kỳ, chi phí draft, selector, head, verify và rollback.
- [ ] So tok/s, p50/p95, peak VRAM và khớp greedy trên holdout. Giữ target đơn nếu không đạt.
