# P4 · KV global và context dài

[Bảng tiến độ](README.md) · [Kiến trúc](../ARCHITECTURE.md) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Chỉ thay KV global theo recipe Meta. Giữ SWA FP16 và đường global FP16 đối chứng. Phân biệt giới hạn bộ nhớ với chất lượng thực đo.

## P4-01

**Chuẩn fractional Q4 cho KV**

Phụ thuộc: P3c-04

- [x] Đọc recipe KV từ revision đã ghim. Viết CPU reference theo nhóm 32 trên chiều head, giữ scale và offset FP16.
- [x] Kiểm vector hằng, zero, số âm, outlier, biên nhóm và rounding với chuẩn Meta.
- [ ] Đảo mã và so metadata từng bit, xác nhận 20 byte mỗi nhóm và ghi lỗi dequant.

Bằng chứng: 25/12/2026 · CPU a40eef9 · tests.test_kv và tools.audit_kv kiểm 72 nhóm với PyTorch theo recipe Meta. Khớp mã, bit metadata và dequant, 20 byte/nhóm. Trên 64 nhóm ngẫu nhiên seed 906, L2 tương đối 0,0782126 và sai số tuyệt đối lớn nhất 0,212508 so với đầu vào FP32. Để mở bước nghiệm thu cuối tới khi P3c-04 hoàn tất.

## P4-02

**Ghi KV global**

Phụ thuộc: P4-01

- [ ] Tính dung lượng theo capacity, 2 KV head và 13 lớp global. Ghi K sau norm và V sau projection.
- [ ] Kiểm địa chỉ theo lớp, K/V, token, head và nhóm. Đọc lại so với chuẩn CPU trên cùng input.
- [ ] Kiểm biên capacity, chunk cuối, reset và vùng canh. Xác nhận 39 lớp local vẫn FP16.

## P4-03

**Đọc tile KV dùng chung**

Phụ thuộc: P4-02, P3a-07

- [ ] Giải mã tile Q4 một lần cho nhiều Q head. Kết hợp với softmax nhiều đoạn.
- [ ] So 1/2/4/8 head với attention dùng KV đã giải mã, kiểm mask và đoạn thiếu.
- [ ] Đo byte đọc, latency, VGPR và LDS. So riêng sai số do giải mã với sai số do kernel.

## P4-04

**Kiểm prefix và sai số dài hạn**

Phụ thuộc: P4-03, P3c-02

- [ ] Chạy prefill, decode và nối prefix với global Q4 qua nhiều vòng SWA.
- [ ] So logits với chạy lại cùng mode, hủy prefix khi chuyển FP16 ↔ Q4.
- [ ] So chuẩn Meta và FP16 về PPL, top-k, truy hồi ở đầu/giữa/cuối. Ghi vị trí lỗi đầu tiên.

## P4-05

**Ma trận context**

Phụ thuộc: P4-04

- [ ] Ước lượng weight, KV, scratch và headroom cho 8K, 128K, 512K, 1M trước cấp phát.
- [ ] Đo TTFT, tốc độ, peak VRAM và truy hồi hai mode tại từng mức khả thi. Ghi rõ OOM, bỏ qua hoặc lỗi chất lượng.
- [ ] Công bố riêng context lớn nhất đạt mọi ngưỡng của mỗi mode và lưu log tái lập.
