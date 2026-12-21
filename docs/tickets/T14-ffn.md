# T14 — K13 và K14 SwiGLU

ACTIVE · Chính · Phụ thuộc [T09](T09-norm.md), [T20a](T20-prefill.md#t20a)

## Thực hiện

Ghép Gate/Up và Down native, giữ đúng SiLU(g)·u. Dùng cùng buffer K03 cho Gate và Up. So bản rời trước khi fuse, đo cả SiLU, chuẩn bị activation và Down. Đối chiếu ngân sách T07. Với weight đã chọn, thử tách mã K03, tiếp theo ghép SiLU(g)·u và lượng tử nhóm 32 cho Down để bỏ buffer Z FP32. Kiểm byte K03 và thời gian cả FFN.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] Đo riêng Gate/Up và Down, kiểm SiLU âm lớn, byte K03 và VGPR so với chạy rời.
- [ ] Lưu lệnh, manifest, log và kết quả T14 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
