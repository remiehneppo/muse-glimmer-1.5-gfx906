# T16 — Loader cố định và bộ nhớ

ACTIVE · Chính · Phụ thuộc [T00](T00-environment.md), [T03](T03-fixtures.md), [T20a](T20-prefill.md#t20a)

[Đã kiểm dự toán trên host](../VERIFICATION_CHECKLIST.md#arena-host) · Chờ đo khi nạp trên MI50.

## Thực hiện

Sinh chỉ mục từ CSV, kiểm file theo [kiến trúc](../ARCHITECTURE.md) và nạp từng phần lên GPU. Tính R từ C và Umax. Dự toán peak cho 39 ring, 13 global, staging nạp file, scratch và ba cấu hình P1/QG/Q. Kiểm offset trên 4 GiB và lỗi trước upload. Đo RSS, swap và cold load gồm hash. Tách thời gian repack, padding, staging và H2D. Kiểm cặp Gate/Up lấy từ hai offset, byte từng vùng sau upload và khả năng nạp lại bản gốc. Không giữ hai bản model trên GPU.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] Ghi vị trí embedding, 52 block, output, KV, byte layout, chi phí nạp và peak RAM/VRAM. File cắt ngắn, sai shape và thiếu bộ nhớ bị từ chối an toàn.
- [ ] Lưu lệnh, manifest, log và kết quả T16 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
