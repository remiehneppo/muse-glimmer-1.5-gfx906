# P2c · Small-M và prefill

[Bảng tiến độ](README.md) · [Kiến trúc](../ARCHITECTURE.md) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Chốt dispatch và phiên bản file target sau khi kiểm đủ M=1/2/4/8/15/16/17/32/64 cùng chunk lẻ.

## P2c-01

**Chuẩn projection nhiều token**

Phụ thuộc: P2a-05, P2b-03

- [ ] Nhận A8 [M,K], scale riêng từng hàng và tổng [M,K/256]. Trả output [M,N].
- [ ] So với M lần GEMV trên hàng zero xen hàng cực trị và token có scale khác nhau.
- [ ] Kiểm M lẻ, stride, biên tile bằng vùng canh và lưu mốc cho năm shape.

## P2c-02

**Small-M**

Phụ thuộc: P2c-01

- [ ] Tái sử dụng tile trọng số cho M=2–16. So activation trong cache và LDS.
- [ ] So output từng token, kiểm không đọc hàng padding ở M=15 và dispatch M=17.
- [ ] Đo thời gian cả batch, mỗi token, VGPR và spill, gồm đường verify 8/16.

## P2c-03

**GEMM prefill**

Phụ thuộc: P2c-01

- [ ] Thử tile 32×64, 64×64, 64×128 với pipeline nạp tile K theo nhóm 256.
- [ ] So chuẩn ở biên M và N, kiểm tile thiếu và nhiều chunk liên tiếp.
- [ ] Ghi TOPS logic, LDS, thời gian prefill gồm A8 và sai số cho cả năm shape.

## P2c-04

**Ngưỡng dispatch**

Phụ thuộc: P2c-02, P2c-03, P2b-07

- [ ] Đưa small-M và GEMM vào autotuner. Đo chồng lấn với GEMV ở hai phía ngưỡng.
- [ ] Kiểm fallback khi M chưa có profile, chunk cuối ngắn, layout không khớp và profile cũ.
- [ ] Lưu kernel và ngưỡng theo shape, xác nhận bằng lượt chạy độc lập.

## P2c-05

**Khóa định dạng target**

Phụ thuộc: P2c-04

- [ ] Chọn layout theo chi phí nạp, VRAM, độ trễ và ngân sách context, ghi version và schema.
- [ ] Tạo lại file từ ba shard và đảo toàn bộ về bit gốc. Kiểm loader từ chối version sai.
- [ ] Nạp lại bằng profile mới và đường dự phòng. So lại chuẩn projection và lưu hash artifact.
