# T14 — K13 và K14 SwiGLU

TODO · Chính · Phụ thuộc [T07](T07-gemv.md), [T09](T09-norm.md)

## Thực hiện

Ghép Gate/Up và Down native, giữ đúng SiLU(g)·u. Dùng cùng buffer K03 cho Gate và Up. So bản rời trước khi fuse, đo cả SiLU, chuẩn bị activation và Down. Đối chiếu ngân sách T07.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] Đo riêng Gate/Up và Down, kiểm tra SiLU ở giá trị âm lớn và báo VGPR so với chạy rời.
- [ ] Lưu lệnh, manifest, log và kết quả T14 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
