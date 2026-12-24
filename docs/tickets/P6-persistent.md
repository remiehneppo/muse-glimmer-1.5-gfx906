# P6 · Persistent kernel có điều kiện

[Bảng tiến độ](README.md) · [Kiến trúc](../ARCHITECTURE.md) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Chỉ thử khi có bằng chứng từ profiler. Đánh giá trên target độc lập, không phụ thuộc P5.

## P6-01

**Xác nhận nút thắt**

Phụ thuộc: P3c-04

- [ ] Phân tích timeline sau fusion, một stream và đánh giá HIP Graphs.
- [ ] Tách thời gian host, launch, HBM và tính toán, ước lượng lợi ích tối đa theo workload.
- [ ] Ghi quyết định thử hoặc dừng cùng log. Nếu dừng, giữ P6-02 chưa mở.

## P6-02

**Thử persistent kernel**

Phụ thuộc: P6-01

- [ ] Khi quyết định thử, chọn một đoạn nóng có đường chuẩn và ngân sách tài nguyên rõ ràng.
- [ ] Kiểm tiến triển khi số workgroup vượt số có thể thường trú, đồng bộ, reset và sai số. Không dựa vào barrier liên workgroup thiếu bảo đảm.
- [ ] Đo occupancy, spill, p50/p95 và tok/s toàn bước so với đường nhanh nhất đã kiểm. Chỉ giữ khi có lợi ích.

Chờ: Chỉ mở khi P6-01 xác nhận chi phí điều phối đủ lớn.
