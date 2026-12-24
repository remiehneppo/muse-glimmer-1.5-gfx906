# P2b · Autotuner và FFN

[Bảng tiến độ](README.md) · [Kiến trúc](../ARCHITECTURE.md) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Có profile chạy được trên đúng stack, đường dự phòng và kết quả so sánh FFN trước/sau fusion.

## P2b-01

**Danh mục kernel**

Phụ thuộc: P2a-07

- [ ] Đặt ID ổn định cho từng kernel, shape, dtype, layout và yêu cầu căn chỉnh.
- [ ] Liệt kê kernel hợp lệ theo M/N/K và cung cấp đường chuẩn tương thích.
- [ ] Thử ID trùng, thiếu kernel, K không hợp lệ và buffer lệch căn. Không dispatch sai layout.

## P2b-02

**Tìm cấu hình gfx906**

Phụ thuộc: P2b-01

- [ ] Sinh cấu hình theo bảng autotuner trong kiến trúc. Lọc Wave64, LDS, tile, unroll, prefetch và vector load.
- [ ] Chạy correctness trước timing, lưu lý do loại, giới hạn số specialization và ghi kích thước binary.
- [ ] Thử tập có kernel sai nhưng nhanh, tập rỗng và kết quả hòa. Lặp lại với cùng seed và ghi độ dao động.

## P2b-03

**Profile và dispatch**

Phụ thuộc: P2b-02

- [ ] Lưu JSON theo model, stack, flags, phiên bản kernel, layout, dtype, op và M/N/K.
- [ ] Khôi phục lựa chọn khi khớp hoàn toàn. Dùng kernel chuẩn khi profile thiếu, lỗi hoặc quá cũ.
- [ ] Đổi từng khóa và layout đang nạp, kiểm ID được gọi và output bằng đường chuẩn.

## P2b-04

**So layout trọng số**

Phụ thuộc: P1-07, P2b-03

- [ ] So metadata tách/xen, load, thứ tự hàng và layout riêng embedding/LM head.
- [ ] Đảo từng layout về nguồn QAT. Đo nạp, VRAM, đọc embedding và quét vocab, tính chi phí bản sao.
- [ ] Lưu lựa chọn theo shape. Loại bản sao không có lợi ích đo được hoặc vượt ngân sách KV và scratch.

## P2b-05

**Gate/up theo cặp**

Phụ thuộc: P2b-04

- [ ] Tính hai hàng cùng chỉ số từ một vector A8 và thử dùng chung activation.
- [ ] Đối chiếu hai nhánh riêng trước SiLU, kiểm cặp đầu/cuối và hàng không đều ở tile cuối.
- [ ] Đo số lần launch, byte trung gian, latency và spill so với hai projection độc lập.

## P2b-06

**SwiGLU và A8 đầu vào down**

Phụ thuộc: P2b-05, P2a-04

- [ ] Gộp SiLU × up và amax cục bộ. Gộp cực đại của toàn bộ 19968 phần tử trước khi tính sx.
- [ ] Đặt cực đại ở tile cuối và thử z toàn 0. So z, scale, mã A8 và tổng nhóm với pipeline tách.
- [ ] Ghi trace và đo latency gồm đồng bộ liên workgroup và ghi z trung gian.

## P2b-07

**Down và post-norm**

Phụ thuộc: P2b-06, P1-08

- [ ] Tính down cùng tổng bình phương cục bộ, gộp toàn hàng, post-norm rồi cộng residual.
- [ ] So trace từng điểm trên block 0–3, 48, 51. Kiểm epsilon và residual đúng một lần.
- [ ] Đo FFN hoàn chỉnh gồm A8, byte trung gian và số launch. Giữ đường tách nếu fusion không cải thiện.
