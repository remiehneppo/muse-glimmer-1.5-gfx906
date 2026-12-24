# P2a · Microbenchmark và GEMV

[Bảng tiến độ](README.md) · [Kiến trúc](../ARCHITECTURE.md) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Có kernel đúng trên MI50 cho M=1 và mốc so sánh cho cả năm shape. Với mỗi kernel HIP, lưu lệnh, ISA, sai số và thời gian theo [quy trình đo](../IMPLEMENTATION_PLAN.md).

## P2a-01

**Bộ đo muse-bench**

Phụ thuộc: P0-04

- [ ] Tách warm-up, correctness và vòng đo bằng HIP events trên cùng stream. Đo wall clock riêng cho toàn bước.
- [ ] Xuất JSON gồm revision, thiết bị, flags, seed, shape, layout, số lần, p50/p95 và tài nguyên kernel.
- [ ] Dùng log giả lập kiểm sai kết quả, thiếu mốc, mốc khác stack và hồi quy vượt ngưỡng. Không xếp hạng kernel sai.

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

## P2a-04

**RMSNorm và A8**

Phụ thuộc: P1-03, P2a-02

- [ ] Viết đường tách norm, amax, RTNE và tổng INT32 rồi thử fusion.
- [ ] Kiểm reduction nhiều wave với cực trị ở wave cuối, input zero, tie, clipping và K=4096/6656/19968.
- [ ] So norm với chuẩn FP32, so chính xác scale, mã và tổng trên cùng input sau norm. Đo cả hai đường.

## P2a-05

**GEMV tham chiếu**

Phụ thuộc: P1-04, P2a-03, P2a-04

- [ ] Nhận W4 [N,K/2], metadata [N,K/256], A8 [K], sx và tổng nhóm. Trả FP32 [N].
- [ ] Kiểm từng dot INT32 và offset phân số, scale đổi giữa nhóm, toàn số âm và chuẩn bằng 0.
- [ ] So CPU trên QKVG, O, gate/up, down, head. Ghi L2 tương đối và lỗi tuyệt đối cực đại trước khi đo mốc.

## P2a-06

**GEMV Wave64**

Phụ thuộc: P2a-05

- [ ] Chuyên biệt M=1 cho năm shape. Thử 8/16/32/64 lane mỗi hàng và load 64/128 bit.
- [ ] Kiểm v_dot4_i32_i8, biên output, VGPR, SGPR, scratch và không cấp phát trong đường launch.
- [ ] So với GEMV tham chiếu trên cùng A8, báo thời gian từng shape và cả chi phí lượng tử.

## P2a-07

**Reduction theo nhóm hoặc cuối hàng**

Phụ thuộc: P2a-06

- [ ] Viết hai biến thể theo kiến trúc. Chỉ một lane cộng offset × tổng cho mỗi nhóm khi dồn cuối hàng.
- [ ] Kiểm dot cục bộ, S bằng 0 và khác 0, scale xen kẽ và 78 nhóm của down.
- [ ] Đo sai số tích lũy và latency xen kẽ. Chỉ đưa biến thể đạt ngưỡng đã chốt vào autotuner.
