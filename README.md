# MI-Kernel

[HTTP cho coding agent và KV cache nhiều phiên](docs/SESSION_CACHE.md) · Hướng dẫn chạy, cấu hình workspace, kiểm thử và kết quả MI50.

Dự án phát triển engine suy luận văn bản cho **Muse Glimmer 1.5 30B trên một AMD Instinct MI50 32 GiB (gfx906)**. Trọng số nền là QAT chính thức của Meta. Khi đổi layout cho Wave64 phải giữ nguyên mã INT4, scale và offset. Target dùng W4A8, assistant DFlash-2 tùy chọn dùng W4A16.

**Đã chốt kiến trúc `grouped`-only ([ADR-0001](docs/adr/ADR-0001-grouped-only-architecture.md)) và loại bỏ hoàn toàn các nhánh nghiên cứu `meta` / `bf16_lut` / `row_split_meta` sau khi kiểm chứng trọn 52 lớp trên MI50 32 GiB (`muse-run`, `tools/chat.py`, `--serve`/`--interactive`).** Hai hướng mở rộng tiếp tục phát triển là **DFlash-2 drafter W4A16** (`--assistant`) và **GPU LoRA uncensored** (`--adapter`). Đối chiếu 52 lớp trên MI50 (`grouped`): tái sử dụng KV prefix qua 2 vòng SWA ring (`4120 → 4136` token) khớp 100% đầu ra và giảm TTFT từ `21,3 s` xuống `227,4 ms`.

- **Prefill trên MI50** đạt 477,61 tok/s ở 128 token, 515,78 ở 256 và **523,39 ở 512**. [Đợt 7](docs/MI50_DECODE_PLAN.md) đo 10 cặp cho mỗi độ dài, với model đã nạp và KV trống.
- **Khởi động target từ NVMe** mất 9,31 giây khi đọc nguội, so với 10,87 giây của loader cũ trên cùng ổ. [Hướng dẫn đo lại](docs/BUILD.md#đo-khởi-động-và-prefill).
- **Decode grouped** đạt **43,5–43,7 tok/s** ở ngữ cảnh ngắn và **40,6–40,9 tok/s** ở 8K với `--adaptive-split-k` ([Đợt 3–5](docs/MI50_DECODE_PLAN.md)), so với `29,3–29,9 tok/s` ở lịch cố định tại mốc [ADR-0001](docs/adr/ADR-0001-grouped-only-architecture.md). Với context 8K, engine dùng khoảng 14,1 GiB VRAM ở Q4 và 14,2 GiB ở FP16.
- **KV global Q4 mặc định (`--kv-mode q4`, P4)**: nén 13 lớp global còn 20 B/nhóm 32 (giữ nguyên 39 lớp local SWA FP16), hỗ trợ từ **8K đến 1M (1.048.576 token)** trên MI50 32 GiB (`1M Q4 = 18.654 MiB`, tiết kiệm `9.152 MiB` so với `fp16` `27.806 MiB`, đạt `2,42 tok/s` tại `pos=1.048.500`; truy hồi 3/3 kim đầu/giữa/cuối vượt cửa sổ SWA 2048 trên `4.463` token; chất lượng tương đương FP16 theo recipe QAT `swaBF16+globalQ4`; vẫn có thể truyền `--kv-mode fp16` khi cần).

Chạy nhanh trên MI50 (sau khi build `build-native-hip`, mặc định `--mode grouped --kv-mode q4`):

~~~sh
uv run --no-project --with tokenizers==0.23.3 python tools/chat.py --interactive --max-tokens 64
~~~

Các hạng mục đã xong: hoàn thành **Target P0–P4 (55/55 ticket)** theo chuẩn Meta QAT gốc (bỏ qua đối chứng Unsloth Q4_K theo chỉ đạo người dùng), **DFlash-2 tùy chọn (`P5`, 8/8 ticket)**, **Profiling (`P6-01`)** và **LoRA tùy chọn trên MI50 (`P7`, 5/5 ticket)** — tổng **69/70 ticket** ở giai đoạn nền tảng (`P6-02` chủ động giữ đóng sau kết luận của `P6-01` rằng chi phí điều phối chỉ còn ~2,8 ms/tok < 9%). Đã mở mới **6 trụ cột tối ưu tài nguyên MI50 (`P8`–`P13`, 25 ticket)** trong [Lộ trình tối ưu MI50](docs/MI50_OPTIMIZATION_ROADMAP.md).

- **DFlash-2 W4A16 tùy chọn (`--assistant .local/glimmer-assistant.mi50`)**: giữ target đơn làm mặc định cho mọi prompt chung; khớp greedy **100%** qua cả biên ring SWA-2048 ([p5-dflash-parity-mi50.json](docs/results/p5-dflash-parity-mi50.json)) và đạt **56,53 tok/s** ở `block=16` (**2,08×**) và **54,31 tok/s** ở `block=8` (**2,00×**) trên sinh mã Python so với `27,15 tok/s` target đơn; tiếng Anh `block=8` đạt **27,98 tok/s** nhỉnh hơn `27,64 tok/s` standalone (`3,26` tok/chu kỳ), còn tiếng Việt (`19,93` vs `27,83 tok/s`) dùng target đơn nhanh hơn ([p5-dflash-bench-mi50.json](docs/results/p5-dflash-bench-mi50.json)).

| Muốn làm gì? | Bắt đầu ở đâu? |
|---|---|
| Build, chạy test hoặc kiểm mẫu thật | [Hướng dẫn chạy](docs/BUILD.md) |
| Xem code hiện có và thiết kế dự kiến | [Kiến trúc](docs/ARCHITECTURE.md) |
| Chọn việc tiếp theo và ghi bằng chứng | [Bảng tiến độ](docs/tickets/README.md) |
| Xem thứ tự triển khai và cách đo | [Kế hoạch P0–P13](docs/IMPLEMENTATION_PLAN.md) |
| Lộ trình tối ưu phần cứng MI50 (`P8`–`P13`) | [Tối ưu MI50 P8–P13](docs/MI50_OPTIMIZATION_ROADMAP.md) |
| Quyết định kiến trúc (`ADR-0001`..`ADR-0003`) | [Chỉ mục ADR](docs/adr/README.md) |
| Đối chiếu tốc độ & điểm nghẽn với `llama.cpp` | [Benchmark vs llama.cpp](docs/BENCHMARK_VS_LLAMACPP.md) |

**LoRA tùy chọn** · [P7](docs/tickets/P7-adapters.md) đã hoàn tất kiểm SHA-256 trên host (`lora-test`) đến tích hợp HIP và đánh giá trên MI50 cho ba adapter `AtomicChat` (`8,21 MiB`), `mrfakename` (`14,83 MiB`) và `meepen` (`59,31 MiB`) qua `--adapter` / `--adapter-strength`. Mặc định giữ Meta INT4 gốc (`off`). Trên MI50, kiểm parity ([p7-lora-parity-mi50.json](docs/results/p7-lora-parity-mi50.json)) xác nhận `strength=0` và tắt về `off` khớp tuyệt đối baseline, chuyển nóng `< 1,1 ms`, khóa prefix/graph tự hủy khi đổi adapter, DFlash-2 tách biệt hoàn toàn; nhánh `grouped` đạt `28,26` / `27,85` / `25,07 tok/s` (`off = 29,32 tok/s`, [p7-lora-eval-mi50.json](docs/results/p7-lora-eval-mi50.json)).

Từ gốc repo, dùng Python 3.10 trở lên để xem checklist mà không cần cài NumPy, ROCm hay tải model.

~~~sh
python3 -m tools.progress
python3 -m tools.progress --phase P0
~~~

Xem [ADR-0001](docs/adr/ADR-0001-grouped-only-architecture.md) cho số đo tại thời điểm chốt **`grouped` + Global Q4 KV mặc định** (`v_dot4_i32_i8`, `29,3–29,9 tok/s` decode, `24,52 TOPS` / `380,9 tok/s` prefill tại M=128) và loại bỏ hoàn toàn code/test của `meta`, `bf16_lut`, `grouped_row` và `row_split_meta`. Các báo cáo lịch sử đã đo được lưu nguyên tại [docs/results/](docs/results/).
