# T00 — Kiểm kê môi trường

ACTIVE · Chính · Phụ thuộc —

## Thực hiện

Áp dụng [ma trận ROCm](../ROCM_MI50.md). Kiểm MI50 32 GiB và HIP gfx906. Đã có bằng chứng cross-compile 7.14.0-3. Lặp trên host đích, kiểm launch và đồng bộ cho từng bộ thư viện riêng. Ghi lỗi từng lớp. Thiếu BLAS chỉ ảnh hưởng T01.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] Tách compile/link khỏi launch. Xác nhận MI50, code object gfx906, cộng đúng 65537 phần tử và ghi ma trận từng stack.
- [ ] Lưu lệnh, manifest, log và kết quả T00 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
