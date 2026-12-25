# P2b · Autotuner và FFN

[Bảng tiến độ](README.md) · [Kiến trúc](../ARCHITECTURE.md) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Có profile chạy được trên đúng stack, đường dự phòng và kết quả so sánh FFN trước/sau fusion.

## P2b-01

**Danh mục kernel**

Phụ thuộc: P2a-07

- [x] Đặt ID ổn định cho từng kernel, shape, dtype, layout và yêu cầu căn chỉnh.
- [x] Liệt kê kernel hợp lệ theo M/N/K và cung cấp đường chuẩn tương thích.
- [ ] Thử ID trùng, thiếu kernel, K không hợp lệ và buffer lệch căn. Không dispatch sai layout.

Bằng chứng: 25/12/2026 · [Danh mục](../../src/catalog.hpp) có tám cấu hình, [40 tổ hợp CPU](../results/p2b-catalog-cpu.json) qua kiểm trên năm shape. ID cũ trả đúng kết quả Meta trên cả năm. [Test host](../../tests/catalog.cpp) kiểm ID trùng, thiếu, sai shape, layout, dtype và từng địa chỉ rỗng hoặc lệch căn. Bộ đo HIP đã cross-compile với bước kiểm trước launch. Chờ kiểm dispatch thực tế trên MI50 và nghiệm thu P2a-07. Xem [lệnh kiểm](../BUILD.md#danh-mục-kernel-gemv).

## P2b-02

**Tìm cấu hình gfx906**

Phụ thuộc: P2b-01

- [x] Sinh cấu hình theo bảng autotuner trong kiến trúc. Lọc Wave64, LDS, tile, unroll, prefetch và vector load.
- [ ] Chạy correctness trước timing, lưu lý do loại, giới hạn số specialization và ghi kích thước binary.
- [x] Thử tập có kernel sai nhưng nhanh, tập rỗng và kết quả hòa. Lặp lại với cùng seed và ghi độ dao động.

Bằng chứng: 25/12/2026 · [Kế hoạch offline](../results/p2b-tune-plan.json) có 24 cấu hình mỗi shape, tổng 120 ca. [Test bộ lọc](../../tests/tuning.cpp) kiểm Wave64, LDS, workgroup và căn chỉnh. [Test xếp hạng](../../tests/test_tune.py) kiểm kernel sai nhưng nhanh, tập rỗng, hòa, ngoại lệ thời gian, thiếu lượt, seed và stack khác nhau. Thử ba lượt thời gian giả lập trên 120 ca cùng seed 906, giữ Meta khi hòa. [Vòng K](../../src/pipeline.hpp) thử đủ chín cặp unroll và prefetch trên tile32 với 128 luồng. [Mô phỏng CPU](../results/p2b-pipeline-cpu.jsonl) khớp grouped trên cả 45 tổ hợp. Đã cross-compile và kiểm ISA. Còn [kiểm số liệu thật trên MI50](../BUILD.md#autotuner-gemv-gfx906).

## P2b-03

**Profile và dispatch**

Phụ thuộc: P2b-02

- [x] Lưu JSON theo model, stack, flags, phiên bản kernel, layout, dtype, op và M/N/K.
- [x] Khôi phục lựa chọn khi khớp hoàn toàn. Dùng kernel chuẩn khi profile thiếu, lỗi hoặc quá cũ.
- [ ] Đổi từng khóa và layout đang nạp, kiểm ID được gọi và output bằng đường chuẩn.

Bằng chứng: 25/12/2026 · [Test profile](../../tests/test_profile.py) dùng số đo giả lập để kiểm khóa môi trường, SHA-256, lỗi tệp, cập nhật nguyên tử và giao tiếp với bộ đo. [Test dispatch CPU](../../tests/dispatch.cpp) kiểm 24 ID, căn chỉnh và layout. Đã cross-compile gfx906 và kiểm ISA. Trên CPU, BF16 LUT khớp từng bit với Meta cho năm shape W4 thật và A8 seed 906. Còn [chạy dispatch trên MI50](../BUILD.md#profile-và-dispatch-gemv) để kiểm đầu ra và ID thực dùng khi đổi từng khóa.

## P2b-04

**So layout trọng số**

Phụ thuộc: P1-07, P2b-03

- [x] So metadata tách/xen, load, thứ tự hàng và layout riêng embedding/LM head.
- [ ] Đảo từng layout về nguồn QAT. Đo nạp, VRAM, đọc embedding và quét vocab, tính chi phí bản sao.
- [ ] Lưu lựa chọn theo shape. Loại bản sao không có lợi ích đo được hoặc vượt ngân sách KV và scratch.

Bằng chứng: 25/12/2026 · [Kiểm layout CPU](../BUILD.md#kiểm-layout-w4-trên-cpu) trên tầng 0, embedding và LM head. Cả 28 ca khôi phục đúng bit QAT. Sáu ca v1 khớp trực tiếp với artifact. Đã mô phỏng địa chỉ load 32/64/128 bit, kiểm đọc lặp và phát hiện lỗi một bit trong [test](../../tests/test_weight_layout.py). Còn đo nạp, VRAM, tra embedding và quét vocab thực trên MI50 trước khi chọn layout.

## P2b-05

**Gate/up theo cặp**

Phụ thuộc: P2b-04

- [x] Tính hai hàng cùng chỉ số từ một vector A8 và thử dùng chung activation.
- [x] Đối chiếu hai nhánh riêng trước SiLU, kiểm cặp đầu/cuối và hàng không đều ở tile cuối.
- [ ] Đo số lần launch, byte trung gian, latency và spill so với hai projection độc lập.

Bằng chứng: 25/12/2026 · [Kết quả CPU](../results/p2b-gate-up-cpu.jsonl) khớp từng bit với đường tính riêng tương ứng trên cả 19.968 cặp của tầng 0 cho ba chế độ. [Test](../../tests/gate_up.cpp) kiểm vùng canh, tile thiếu cặp và làm tròn BF16 ở điểm giữa. [Bộ đo HIP](../BUILD.md#gate-và-up-theo-cặp) đã cross-compile và kiểm ISA sáu kernel Wave64. Chưa đo latency thực trên MI50.

## P2b-06

**SwiGLU và A8 đầu vào down**

Phụ thuộc: P2b-05, P2a-04

- [x] Gộp SiLU × up và amax cục bộ. Gộp cực đại của toàn bộ 19968 phần tử trước khi tính sx.
- [x] Đặt cực đại ở tile cuối và thử z toàn 0. So z, scale, mã A8 và tổng nhóm với pipeline tách.
- [ ] Ghi trace và đo latency gồm đồng bộ liên workgroup và ghi z trung gian.

Bằng chứng: 25/12/2026 · [Đối chiếu CPU](../results/p2b-swiglu-cpu.json) trên 402 ca trace Meta và 4 ca tổng hợp. Hai đường khớp bit, không đổi scale, mã A8 hoặc tổng nhóm so với chuẩn NumPy. [Bộ đo HIP](../BUILD.md#swiglu-và-a8-trước-down) đã cross-compile và kiểm ISA bốn kernel Wave64. Còn đo latency thực tế trên MI50.

## P2b-07

**Down và post-norm**

Phụ thuộc: P2b-06, P1-08

- [x] Tính down cùng tổng bình phương cục bộ, gộp toàn hàng, post-norm rồi cộng residual.
- [x] So trace từng điểm trên block 0–3, 48, 51. Kiểm epsilon và residual đúng một lần.
- [ ] Đo FFN hoàn chỉnh gồm A8, byte trung gian và số launch. Giữ đường tách nếu fusion không cải thiện.

Bằng chứng: 25/12/2026 · [Trace CPU](../results/p2b-down-cpu.jsonl) kiểm token cuối của ba tác vụ ở sáu block cho cả ba nhánh. [Test post-norm](../../tests/down.cpp) kiểm epsilon, hệ số centered, hàng cuối và residual đúng một lần. [Bộ đo down](../BUILD.md#down-và-post-norm) đã cross-compile gfx906 và kiểm ISA. [Bộ đo FFN trọn vẹn](../BUILD.md#ffn-từ-residual-đến-residual) nối hai lần A8 trên cùng stream. [Kiểm CPU](../results/p2b-ffn-cpu.jsonl) cho thấy grouped thay đổi 684 mã A8 sau SwiGLU. Còn đo trên MI50 trước khi chọn giữa 10 và 6 launch.
