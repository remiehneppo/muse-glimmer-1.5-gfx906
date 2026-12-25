# P3c · Phiên và điều phối

[Bảng tiến độ](README.md) · [Kiến trúc](../ARCHITECTURE.md) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — So kết quả với chạy từ đầu và đo TTFT trước khi mở DFlash-2. Không chia sẻ KV giữa các phiên.

## P3c-01

**Nhận diện prefix**

Phụ thuộc: P3b-04

- [x] Kiểm quan hệ tiền tố theo ID khi nối, trùng, ngắn hơn và phân nhánh.
- [x] Lưu ID đã ghi KV, vị trí tuyệt đối, revision, tokenizer, chế độ KV và validity của logits cuối.
- [ ] Kiểm token vừa lấy mẫu chưa ghi, hậu tố rỗng, đổi mode và reset. Hủy cache khi không tương thích.

Bằng chứng: 25/12/2026 · [PrefixState](../../src/prefix.hpp) giữ lịch sử token và vị trí riêng cho từng phiên. [Test CPU](../../tests/prefix.cpp) kiểm đổi adapter, hệ số, nhánh số học, revision, tokenizer và KV, token lấy mẫu chưa ghi, logits hết hiệu lực, nhánh khác sau 5.000 token và lỗi giữa chừng. Đã kiểm metadata với callback mô phỏng. Còn nối vòng sinh để kiểm việc bỏ KV thật khi đổi cấu hình.

## P3c-02

**Tái sử dụng KV trong phiên**

Phụ thuộc: P3c-01, P3b-05

- [ ] Chạy riêng hậu tố, dùng logits hợp lệ khi trùng. Tính lại khi mất lịch sử SWA.
- [ ] So logits và ID với chạy từ đầu cho nối, trùng, rút ngắn, phân nhánh và hai vòng ring.
- [ ] Ghi số ID thực sự xử lý, TTFT lạnh/ấm và peak VRAM cho cùng prompt.

## P3c-03

**Một stream và workspace**

Phụ thuộc: P3b-05

- [ ] Cấp phát trước decode, đưa vị trí và trạng thái sampler lên GPU.
- [ ] Dùng profiler kiểm không cấp phát hay đồng bộ host theo lớp. Kiểm reset, lỗi và số lần copy.
- [ ] So kết quả với đường chuẩn, lưu timeline, số launch, khoảng trống GPU và p50/p95.

## P3c-04

**Đánh giá HIP Graphs**

Phụ thuộc: P3c-02, P3c-03

- [ ] Từ timeline, ghi quyết định có cần capture decode shape cố định hay không.
- [ ] Nếu thử capture, kiểm đổi shape, buffer, prefix, replay và fallback. Nếu bỏ qua, ghi bằng chứng chi phí launch thấp.
- [ ] So chất lượng, TTFT và latency khi có thử nghiệm. Ghi đường mặc định và lý do chọn.
