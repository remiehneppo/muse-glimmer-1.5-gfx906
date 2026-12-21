# T13 — K12 Attention output

ACTIVE · Chính · Phụ thuộc [T11](T11-local.md), [T12](T12-global.md)

## Thực hiện

Ghép 32×128, nhân sigmoid(G) bằng expf và reciprocal (v_exp_f32 là exp2, cần hệ số log2(e)) trước GEMV 4096 → 6656. Thử fuse vào bước chuẩn bị Q8.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] So gate và output tại G=0,±80 và mẫu thật, đo chi phí fusion.
- [ ] Lưu lệnh, manifest, log và kết quả T13 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
