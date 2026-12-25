# P2a · Microbenchmark và GEMV

[Bảng tiến độ](README.md) · [Kiến trúc](../ARCHITECTURE.md) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Có kernel đúng trên MI50 cho M=1 và mốc so sánh cho cả năm shape. Với mỗi kernel HIP, lưu lệnh, ISA, sai số và thời gian theo [quy trình đo](../IMPLEMENTATION_PLAN.md).

## P2a-01

**Bộ đo muse-bench**

Phụ thuộc: P0-04

- [ ] Tách warm-up, correctness và vòng đo bằng HIP events trên cùng stream. Đo wall clock riêng cho toàn bước.
- [ ] Xuất JSON gồm revision, thiết bị, flags, seed, shape, layout, số lần, p50/p95 và tài nguyên kernel.
- [x] Dùng log giả lập kiểm sai kết quả, thiếu mốc, mốc khác stack và hồi quy vượt ngưỡng. Không xếp hạng kernel sai.

Bằng chứng: 25/12/2026 · [muse-bench](../../src/bench.hip.cpp) đã cross-compile với ROCm 7.14.0-3. [Kiểm thống kê](../../tests/bench_stats.cpp) và [log giả lập](../../tests/test_bench_compare.py) trên CPU kiểm lỗi số học, thiếu mốc, khác stack và hồi quy từng phân vị. Máy không có KFD, chạy thử trả mã 1 và stdout rỗng. Hai bước đo thời gian và xuất báo cáo thật chờ MI50.

## P2a-02

**Mốc phần cứng**

Phụ thuộc: P0-05, P2a-01

- [ ] Chạy dot4, đọc HBM, copy và launch rỗng lặp lại cùng điều kiện với probe.
- [ ] Đối chiếu checksum và công thức byte đọc/ghi, ghi xung, nhiệt độ và độ dao động.
- [ ] Lưu mốc theo stack. Xác nhận hai lần chạy cùng cấu hình cho báo cáo so sánh được.

## P2a-03

**Unpack trên GPU**

Phụ thuộc: P1-05, P2a-02

- [ ] Tách mỗi dword thành hai nhóm bốn byte cho dot4, thử load 64/128 bit đúng căn chỉnh.
- [ ] So mọi mã với CPU trên byte 0x00–0xff, hàng cuối và biên tile. Đặt vùng canh trước/sau output.
- [ ] Kiểm vùng canh nguyên vẹn và đo GB/s theo byte layout thực, báo riêng chi phí ghi output.

Bằng chứng: 25/12/2026 · [muse-unpack](../../src/unpack.hip.cpp) đã cross-compile gfx906. ISA xác nhận các lệnh đọc 32/64/128 bit riêng biệt. [Test từng byte](../../tests/unpack.cpp) và [mô phỏng block](../../tests/unpack_tile.cpp) kiểm 188.835.840 mã trên ba ma trận tổng hợp qua ba độ rộng đọc, thêm các ca biên và lỗi vùng canh. Chờ [chạy trên MI50](../BUILD.md#kiểm-tách-mã-w4) để nghiệm thu và ghi GB/s.

## P2a-04

**RMSNorm và A8**

Phụ thuộc: P1-03, P2a-02

- [ ] Viết đường tách norm, amax, RTNE và tổng INT32 rồi thử fusion.
- [ ] Kiểm reduction nhiều wave với cực trị ở wave cuối, input zero, tie, clipping và K=4096/6656/19968.
- [ ] So norm với chuẩn FP32, so chính xác scale, mã và tổng trên cùng input sau norm. Đo cả hai đường.

Bằng chứng: 25/12/2026 · [Mô phỏng CPU](../results/p2a-norm-cpu.json) kiểm 469 vector từ trace Meta và 15 ca tổng hợp. L2 tương đối lớn nhất 1,55 × 10⁻⁷. Cả 484 scale, 3.275.264 mã và 12.794 tổng nhóm khớp. [Test A8](../../tests/a8.cpp) kiểm RTNE và hai phía điểm hòa. [Ba kernel HIP](../../src/norm.hip.cpp) đã cross-compile Wave64, ISA có chuyển FP16 và RTNE. Chờ [chạy tách và gộp](../BUILD.md#rmsnorm-và-a8) trên MI50 để kiểm nhiều wave và đo thời gian.

## P2a-05

**GEMV tham chiếu**

Phụ thuộc: P1-04, P2a-03, P2a-04

- [x] Nhận W4 [N,K/2], metadata [N,K/256], A8 [K], sx và tổng nhóm. Trả FP32 [N].
- [ ] Kiểm từng dot INT32 và offset phân số, scale đổi giữa nhóm, toàn số âm và chuẩn bằng 0.
- [ ] So CPU trên QKVG, O, gate/up, down, head. Ghi L2 tương đối và lỗi tuyệt đối cực đại trước khi đo mốc.

Bằng chứng: 25/12/2026 · a40eef9 · [Ba kernel](../../src/gemv.hpp) nhận layout v1, cùng A8 và sx. [Mô phỏng CPU](../results/p2a-gemv-cpu.txt) trên 5 shape thật với seed 906 qua 15 tổ hợp W4A8 với chuẩn Meta. Sai số L2 tương đối lớn nhất so với chuẩn cùng nhánh 3,69 × 10⁻⁸. [Kiểm dot](../../tests/group_dot.cpp) bao phủ từng vị trí byte, mọi cặp byte W4 và A8 có dấu. [Kiểm đầu vào](../../tests/test_bench_input.py) dùng A8 toàn âm, offset phân số, scale xen kẽ và đầu ra bằng 0. Trên năm shape, 7.143.552 dot INT32 khớp chính xác với phép tính vô hướng CPU. L2 tương đối của grouped so với Meta vẫn là 0,143–0,166%. Đã cross-compile `audit_dots` để kiểm từng nhóm ngoài vòng đo. Cần kiểm dot trên GPU và chạy [quy trình đo](../BUILD.md#so-ba-nhánh-gemv) trước khi nghiệm thu.

## P2a-06

**GEMV Wave64**

Phụ thuộc: P2a-05

- [x] Chuyên biệt M=1 cho năm shape. Thử 8/16/32/64 lane mỗi hàng và load 64/128 bit.
- [ ] Kiểm v_dot4_i32_i8, biên output, VGPR, SGPR, scratch và không cấp phát trong đường launch.
- [ ] So với GEMV tham chiếu trên cùng A8, báo thời gian từng shape và cả chi phí lượng tử.

Bằng chứng: 25/12/2026 · `tools/check-isa.sh build-native-hip/isa` xác nhận bốn kernel GEMV cơ sở, 12 kernel chuyên biệt và hai kernel kiểm tra gfx906 Wave64, 32 lane/hàng, dot4 trong cả hai cách cộng grouped và hai kernel kiểm tra. Số VGPR/SGPR và byte LDS lần lượt là meta 31/16 và 0, grouped 19/20 và 0, bf16_lut 27/20 và 256, grouped_row 17/20 và 0. Private segment bằng 0 cho cả bốn. [Mô phỏng 20 tổ hợp](../results/p2a-lanes-cpu.jsonl) trên năm shape và bốn cấu hình cho đầu ra khớp chính xác với grouped. [Test biên](../../tests/test_gemv_lanes.py) phát hiện sai lệch một ULP ở hàng cuối. ISA kiểm độ rộng đọc, dot4 và private segment từng kernel chuyên biệt. Chờ [kiểm vùng canh và đo trên MI50](../BUILD.md#so-số-lane-mỗi-hàng) cùng chi phí tạo A8.

## P2a-07

**Reduction theo nhóm hoặc cuối hàng**

Phụ thuộc: P2a-06

- [x] Viết hai biến thể theo kiến trúc. Chỉ một lane cộng offset × tổng cho mỗi nhóm khi dồn cuối hàng.
- [ ] Kiểm dot cục bộ, S bằng 0 và khác 0, scale xen kẽ và 78 nhóm của down.
- [ ] Đo sai số tích lũy và latency xen kẽ. Chỉ đưa biến thể đạt ngưỡng đã chốt vào autotuner.

Bằng chứng: 25/12/2026 · [Hai cách cộng](../../src/gemv.hpp) đã cross-compile gfx906. [Ca down tổng hợp](../../tests/test_reduction.py) kiểm 78 nhóm với tổng bằng 0, âm và dương, scale xen kẽ, offset phân số và nhóm cuối riêng. [Mô phỏng CPU](../results/p2a-reductions-cpu.jsonl) kiểm 228.593.664 dot cục bộ trên năm shape, sai lệch L2 tương đối lớn nhất giữa hai cách cộng là 5,21 × 10⁻⁷. Chờ [kiểm dot và đo xen kẽ trên MI50](../BUILD.md#so-hai-cách-cộng-của-grouped) trước khi chọn biến thể.
