# T16 — Loader cố định và bộ nhớ

TODO · Chính · Phụ thuộc [T00](T00-environment.md), [T03](T03-fixtures.md)

## Thực hiện

Sinh chỉ mục từ CSV, kiểm file theo [kiến trúc](../ARCHITECTURE.md) và nạp từng phần lên GPU. Tính R từ C và Umax. Dự toán peak cho 39 ring, 13 global, staging nạp file, scratch và ba cấu hình P1/QG/Q. Kiểm offset trên 4 GiB và lỗi trước upload. Đo RSS, swap và cold load gồm hash.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] Ghi vị trí embedding, 52 block, output, KV và peak RAM/VRAM. File cắt ngắn, sai shape và thiếu bộ nhớ bị từ chối an toàn.
- [ ] Lưu lệnh, manifest, log và kết quả T16 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
