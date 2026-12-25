# MI-Kernel

Dự án phát triển engine suy luận văn bản cho **Muse Glimmer 1.5 30B trên một AMD Instinct MI50 32 GiB (gfx906)**. Trọng số nền là QAT chính thức của Meta. Khi đổi layout cho Wave64 phải giữ nguyên mã INT4, scale và offset. Target dùng W4A8, assistant DFlash-2 tùy chọn dùng W4A16.

**Đã có converter Safetensors → .mi50, kiểm tokenizer, trace 52 lớp W4A8 trên CPU, probe HIP, [kiểm tách mã W4](docs/BUILD.md#kiểm-tách-mã-w4), [RMSNorm và A8](docs/BUILD.md#rmsnorm-và-a8) và bộ đo GEMV với [danh mục kernel](docs/BUILD.md#danh-mục-kernel-gemv).** Đã cross-compile cho gfx906. Chưa có số đo trên MI50 hoặc CLI sinh văn bản.

| Muốn làm gì? | Bắt đầu ở đâu? |
|---|---|
| Build, chạy test hoặc kiểm mẫu thật | [Hướng dẫn chạy](docs/BUILD.md) |
| Xem code hiện có và thiết kế dự kiến | [Kiến trúc](docs/ARCHITECTURE.md) |
| Chọn việc tiếp theo và ghi bằng chứng | [Bảng tiến độ](docs/tickets/README.md) |
| Xem thứ tự triển khai và cách đo | [Kế hoạch P0–P7](docs/IMPLEMENTATION_PLAN.md) |

**[FFN từ residual đến residual](docs/BUILD.md#ffn-từ-residual-đến-residual)** · Trên [18 vị trí kiểm thử CPU](docs/results/p2b-ffn-cpu.jsonl), sai số L2 tương đối lớn nhất của grouped so với Meta là 1,239%. Tại cùng vị trí, sai số giảm còn 0,0692% khi cấp A8 chuẩn của Meta cho phép chiếu down.

**[Prefix phiên](docs/tickets/P3c-runtime.md#p3c-01)** · Đã kiểm logic theo dõi ID và trạng thái phiên trên CPU. Việc tái sử dụng KV trong runtime còn chờ tích hợp.

**LoRA tùy chọn** · [P7](docs/tickets/P7-adapters.md) đã ghim ba adapter AtomicChat, mrfakename và meepen để kiểm thử riêng với target. Mặc định giữ Meta INT4 gốc. [Kiểm CPU 52 lớp](docs/BUILD.md#trace-lora-xuyên-suốt-52-lớp) đã chạy 12 cấu hình với ba chuỗi cố định. [Báo cáo 67 vị trí](docs/results/p7-trace.json) đo độ lệch phân phối token. Chưa đánh giá chất lượng sinh tự do hoặc tích hợp LoRA vào HIP.

Từ gốc repo, dùng Python 3.10 trở lên để xem checklist mà không cần cài NumPy, ROCm hay tải model.

~~~sh
python3 -m tools.progress
python3 -m tools.progress --phase P0
~~~

Xem [hướng dẫn converter CPU](docs/BUILD.md#converter-cpu) để tạo và kiểm artifact. Xem [cách chạy trace](docs/BUILD.md#trace-cpu-52-lớp), [sai lệch grouped](docs/results/p1-trace.json) và [đối chiếu BF16 LUT](docs/results/p1-bf16-lut.json).

[Autotuner GEMV](docs/BUILD.md#autotuner-gemv-gfx906) lập 120 ca đo cho năm shape. Mặc định chỉ xếp hạng cấu hình cho đầu ra khớp từng bit với Meta trên cùng thiết bị. Đã có [lệnh lưu và kiểm tra profile](docs/BUILD.md#profile-và-dispatch-gemv). Chưa đo profile trên MI50. [Kiểm layout W4 trên CPU](docs/BUILD.md#kiểm-layout-w4-trên-cpu) đã khôi phục đúng từng bit QAT cho 28 ca.

**Giữ cả ba nhánh `meta`, `grouped` và `bf16_lut` để đo trên MI50.** Chưa chọn mặc định. [Quy trình GEMV](docs/BUILD.md#so-ba-nhánh-gemv) dùng `meta` làm chuẩn duy nhất cho sai số và hệ số tăng tốc trên năm shape. [Kết quả hiện tại](docs/results/p2a-gemv-cpu.txt) là mô phỏng CPU. Đã đối chiếu chính xác 7.143.552 tích vô hướng INT32 của nhánh `grouped` trước khi áp offset và scale. [Bốn cấu hình lane](docs/BUILD.md#so-số-lane-mỗi-hàng) và [hai cách cộng của grouped](docs/BUILD.md#so-hai-cách-cộng-của-grouped) được kiểm riêng, giữ nguyên ba nhánh đo chính.
