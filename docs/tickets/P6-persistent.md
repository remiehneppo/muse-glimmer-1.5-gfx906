# P6 · Persistent kernel có điều kiện

[Bảng tiến độ](README.md) · [Kiến trúc](../ARCHITECTURE.md) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Chỉ thử khi có bằng chứng từ profiler. Đánh giá trên target độc lập, không phụ thuộc P5.

## P6-01

**Xác nhận nút thắt**

Phụ thuộc: P3c-04

- [x] Phân tích timeline sau fusion, một stream và đánh giá HIP Graphs.
- [x] Tách thời gian host, launch, HBM và tính toán, ước lượng lợi ích tối đa theo workload.
- [x] Ghi quyết định thử hoặc dừng cùng log. Nếu dừng, giữ P6-02 chưa mở.

Bằng chứng: 26/12/2026 · MI50 32 GiB · Sau fusion và HIP Graph, tổng thời gian một bước decode `grouped` là `33,47–34,28 ms` (`projected_52_op_ms=30,64–30,72 ms`, `host_gap_ms=0,01 ms`). Phần đọc HBM/tính toán GEMV+LM-head chiếm ~`23,6 ms` (70%), op norm/SwiGLU/attention chiếm ~`7,1 ms` (21%), còn khoảng trống chuyển kernel/barrier phần cứng giữa 577 launch chỉ còn ~`2,8 ms` (< 9%, lợi ích tối đa < `2,5 tok/s`). Quyết định **dừng, giữ P6-02 chưa mở** để ưu tiên P5 DFlash-2 (verify block 16 qua `Prefill16x64`). Log: [p3c-decode-profile-mi50.jsonl](../results/p3c-decode-profile-mi50.jsonl), [p3c-hip-graph-mi50.json](../results/p3c-hip-graph-mi50.json).

## P6-02

**Thử persistent kernel**

Phụ thuộc: P6-01

- [ ] Khi quyết định thử, chọn một đoạn nóng có đường chuẩn và ngân sách tài nguyên rõ ràng.
- [ ] Kiểm tiến triển khi số workgroup vượt số có thể thường trú, đồng bộ, reset và sai số. Không dựa vào barrier liên workgroup thiếu bảo đảm.
- [ ] Đo occupancy, spill, p50/p95 và tok/s toàn bước so với đường nhanh nhất đã kiểm. Chỉ giữ khi có lợi ích.

Chờ: Dừng theo kết quả P6-01 (chi phí điều phối < 9% / ~2,8 ms; ưu tiên P5 DFlash-2).
