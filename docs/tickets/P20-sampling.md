# P20 · Sampling DFlash-2

[ADR-0004](../adr/ADR-0004-dflash-sampling.md) · [Báo cáo MI50](../results/mi50-p20.md)

## P20-01

**Lấy mẫu target theo hàng (T3)**

Phụ thuộc: P18-07

- [x] Tách verify khỏi argmax và dùng workspace logits sau softcap.
- [x] Đối chiếu Top-K, Top-P và RNG trên dữ liệu tổng hợp và trace.

Bằng chứng: [Kiểm tra HIP](../../tests/spec_sampling.hip.cpp)

## P20-02

**Sample-and-Match (T3)**

Phụ thuộc: P20-01

- [x] Chọn prefix, token khác đầu tiên hoặc token thưởng và commit đúng con trỏ.
- [x] Đối chiếu toàn chuỗi ID target, greedy và Sample-and-Match trên mô hình đầy đủ.

Bằng chứng: [Driver](../../src/engine.hpp)

## P20-03

**Selector có điều kiện (T3)**

Phụ thuộc: P20-01

- [x] Lưu Q của 16 ứng viên và tách graph selector.
- [x] Kiểm tra predecessor, nhiệt độ và luồng số ngẫu nhiên.

Bằng chứng: [Oracle](../../tests/spec_sampling.hip.cpp)

## P20-04

**Rejection sampling Wave64 (T3)**

Phụ thuộc: P20-03

- [x] Đối chiếu quyết định chấp nhận và phân phối dư với FP64.
- [x] Kiểm tra KL, PPL, top-1 trên holdout vi/en/Python với block 4/8/16, needle 2K, code và tool calling bằng [audit P20](../../tools/audit_p20.py).

Bằng chứng: [Số đo](../results/mi50-p20.json)

## P20-05

**Tối ưu gfx906 (T3)**

Phụ thuộc: P20-01

- [x] Đo Top-K theo hàng, kiểm Wave64 và spill.
- [x] So sánh LM-head hợp nhất softcap với baseline trên MI50 rảnh, kiểm từng logit và giới hạn occupancy bằng HIP.
- [ ] Đo occupancy thực tế bằng bộ đếm phần cứng.

Bằng chứng: [Báo cáo](../results/mi50-p20.md)

## P20-06

**Chọn theo chi phí (T3)**

Phụ thuộc: P20-02, P20-04

- [x] Hiệu chỉnh theo context, block và phương pháp, thử lại sau cooldown.
- [x] Kiểm tra trace và profile không làm mất hiệu chỉnh Auto của request thường khi đổi Top-K.
- [x] Chạy ABBA toàn mô hình, block 4 với và không có LoRA. Loại lượt không verify khỏi phép kiểm parity.
- [x] [Đo điểm hòa vốn trên MI50](../results/mi50-dflash-diagnosis.md) cho block 4/8/16 và kiểm tra phiên nối tiếp từ prefix 8K có LoRA.
- [x] [Giới hạn thăm dò Auto theo chi phí mỗi token và ngân sách đầu ra](../results/mi50-dflash-auto.md), kiểm tra bộ đếm verify và đối chiếu Top-K hợp nhất softcap.
- [ ] Xác định cấu hình khởi đầu Auto từ holdout dài.

Bằng chứng: [Scheduler](../../tests/speculative_scheduler.cpp)

## P20-07

**Rollback và khôi phục phiên (T3)**

Phụ thuộc: P20-02, P20-04

- [x] Kiểm thử host qua biên SWA, EOS, dừng theo chuỗi và huỷ.
- [x] Đối chiếu GPU sau đổi phiên và seed, với và không có adapter, kiểm tra riêng HBM2/RAM ở 262.135 token có prefix tổng hợp.
- [x] [Đối chiếu khôi phục L1 với DFlash-2 sau prefill thật tới 256K](../results/mi50-dflash-auto.md), cùng seed và cùng lịch trên MI50.

Bằng chứng: [Coordinator](../../tests/session_coordinator.cpp) và [gateway](../../tests/test_server.py)

## P20-08

**Quan sát và phát hành (T3)**

Phụ thuộc: P20-06, P20-07

- [x] Đồng bộ JSONL, metrics, dashboard, hướng dẫn và script.
- [x] Dùng chung quy tắc fallback cho CLI và gateway, trả `verify_ms: null` khi không đo.
- [x] Đặt probabilistic block 4 cho [launcher 256K](../../tools/serve.sh) và kiểm tra [ghi đè cấu hình](../../tests/test_launcher.py).
- [ ] Xác nhận các ngưỡng hiệu năng và chất lượng trước khi chuyển mặc định chung cho CLI và gateway.

Bằng chứng: [Hướng dẫn](../BUILD.md)
