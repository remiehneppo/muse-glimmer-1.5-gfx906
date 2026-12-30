# P21 · Phục vụ ba phiên DFlash

[ADR-0005](../adr/ADR-0005-multi-request.md) · [Báo cáo](../results/mi50-p21.md) · T3

## P21-01

**Đo đường cơ sở**

Phụ thuộc: P11-03

- [x] Ghi cấu hình 256K, 3 session cache, LoRA, DFlash và baseline HTTP/Pi.

Bằng chứng: [S=1](../results/p21-baseline.json).

## P21-02

**KV đa phiên và L1**

Phụ thuộc: P21-01

- [x] Trừ KV, logits, verify và dự phòng graph khỏi L1, giữ ngân sách L2.
- [x] Khởi tạo ba slot 256K cùng target, assistant, LoRA và vision.

Bằng chứng: [Workspace](../../tests/workspace.cpp), [MI50](../results/p21-load.json).

## P21-03

**Giao thức JSONL theo handle**

Phụ thuộc: P21-02

- [x] Tách ACK, dừng, hủy, lỗi và terminal event theo handle riêng.
- [x] Fuzz 10.000 thao tác với ACK cũ, slot tái sử dụng và client chậm.

Bằng chứng: [Kiểm thử host](../../tests/multi_serve.cpp).

## P21-04

**Lập lịch liên tục**

Phụ thuộc: P21-03

- [x] Đưa request mới vào slot trống, xen kẽ chunk prefill, nhường lượt khi chờ ACK.
- [x] Xác nhận ba khoảng sinh token chồng nhau khi có từ ba client.

Bằng chứng: [Tải HTTP](../results/p21-load.json).

## P21-05

**Gộp target theo đoạn**

Phụ thuộc: P21-04

- [x] Dùng chung projection và LM head, tách attention và KV theo phiên.
- [x] So sánh từng token trên lịch fixed với S=1.
- [x] Đếm lượt target thực theo độ rộng 1–3 và bỏ vòng sao chép logits khi chỉ còn một request.
- [x] Đo đường HIP Graph cho batch target và tối ưu dispatch khi B thay đổi.

Bằng chứng: [Kiểm tra sau review](../results/p21-fixes.json), [Parity](../results/p21-parity.json).

## P21-06

**DFlash đa phiên**

Phụ thuộc: P21-04

- [x] Tách assistant KV, proposal, taps, rollback, RNG, calibration và graph từng phiên.
- [x] Chạy DFlash ba phiên, gom verification target và đối chiếu greedy, sample-and-match, probabilistic trên các cấu hình block 4, 8, 16.
- [x] Gom projection LM head của assistant (block 4 và 8) giữa các phiên và kiểm định phân phối sampling đa phiên trên tập holdout ghép cặp seed VI/EN/Python.

Bằng chứng: [Kiểm tra sau review](../results/p21-fixes.json), [Parity](../results/p21-parity.json), [block 8](../results/p21-block8.json), [block 16](../results/p21-block16.json), [telemetry](../results/p21-load.json).

## P21-07

**Gateway và quan sát**

Phụ thuộc: P21-03

- [x] Xếp hàng theo workspace, tuần tự theo session, cập nhật dashboard, health và metrics.
- [x] Xác nhận phiên bận không chặn phiên độc lập trong cùng workspace, vẫn giữ FIFO theo session.
- [x] Giữ FIFO trước token hóa, hủy khi chuẩn bị và thu hồi worker quá hạn sau khi các phiên khỏe kết thúc.
- [x] Kiểm tra hủy riêng, stop, lỗi worker, backpressure và vision độc quyền.
- [x] Hiển thị từng slot, tổng tốc độ, hàng đợi theo workspace và L1 hữu dụng. [Kiểm thử Chromium](../../tests/dashboard_ui.py) kiểm tra cả khi đổi slot trong lúc chờ hủy.

Bằng chứng: [Kiểm thử gateway](../../tests/test_serve_mux.py), [Pi](../results/p21-candidate.json).

## P21-08

**Cổng phát hành launcher**

Phụ thuộc: P21-05, P21-06, P21-07

- [x] Hỗ trợ chọn 1–3 slot trong launcher và gateway.
- [ ] Kiểm tra 3 prompt sát 256K, 60 phút tải hỗn hợp, cache L1/L2 và giới hạn RAM.
- [x] Đo hồi quy đơn phiên ≤5% trên prompt ngắn sau warmup (4 lượt, giảm 2,08%). [Kết quả](../results/p21-dispatch.json).
- [x] Đo throughput cache nóng ≥1,2× tại 8K và 32K (1,402× và 1,4454×). [Số liệu sau review](../results/p21-fixes.json).
- [ ] Queue p50 giảm ≥70% cho 4–32 client so với S=1. Chỉ 4 client đạt. Các mức 8, 16 và 32 giảm 7,64%, 7,42% và 1,23%.
- [x] Chuyển mặc định launcher 256K sang 3 theo yêu cầu triển khai, giữ tùy chọn `--batch-slots 1`. Các cổng hiệu năng và tải dài vẫn mở.

Bằng chứng: [Launcher](../../tools/serve.sh), [hướng dẫn](../BUILD.md).
