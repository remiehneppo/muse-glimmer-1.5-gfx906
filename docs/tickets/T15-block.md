# T15 — Ghép và kiểm nhóm bốn block

ACTIVE · Chính · Phụ thuộc [T13](T13-gate.md), [T14](T14-ffn.md), [T16](T16-runtime.md)

[Tiến độ ngoại tuyến ngày 21/12/2026](../VERIFICATION_CHECKLIST.md#group-host) · Chưa nghiệm thu toàn ticket.

[Kiểm tra trace và K03 trên host](../VERIFICATION_CHECKLIST.md#trace-host) · Chưa chạy trên GPU.

## Thực hiện

Ghép attention, gate, FFN và hai residual, kiểm local 0, global 3 rồi cả chuỗi 0–3 và block cuối. So từng tensor với T03 trước khi chạy 52 layer.

Xem [kế hoạch](../IMPLEMENTATION_PLAN.md) và [hợp đồng kernel](../KERNEL_SPEC.md).

## Nghiệm thu

- [ ] So block 0,3,48,51 và chuỗi 0–3 với fixture, báo ms/block local và global.
- [ ] Lưu lệnh, manifest, log và kết quả T15 theo [quy trình đo](../BENCHMARK.md).
- [ ] Cập nhật [trạng thái](README.md) và [checklist](../VERIFICATION_CHECKLIST.md) kèm đường dẫn bằng chứng.
