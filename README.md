# MI-Kernel

[HTTP cho coding agent và KV cache nhiều phiên](docs/SESSION_CACHE.md) · Hướng dẫn chạy, cấu hình workspace, kiểm thử và kết quả MI50.

Dự án phát triển engine suy luận văn bản cho **Muse Glimmer 1.5 30B trên một AMD Instinct MI50 32 GiB (gfx906)**. Trọng số nền là QAT chính thức của Meta. Khi đổi layout cho Wave64 phải giữ nguyên mã INT4, scale và offset. Target dùng W4A8, assistant DFlash-2 tùy chọn dùng W4A16.

**Đã chốt kiến trúc `grouped`-only ([ADR-0001](docs/adr/ADR-0001-grouped-only-architecture.md)) và loại bỏ hoàn toàn các nhánh nghiên cứu `meta` / `bf16_lut` / `row_split_meta` sau khi kiểm chứng trọn 52 lớp trên MI50 32 GiB (`muse-run`, `tools/chat.py`, `--serve`/`--interactive`).** Hai hướng mở rộng tiếp tục phát triển là **DFlash-2 drafter W4A16** (`--assistant`) và **GPU LoRA uncensored** (`--adapter`). Đối chiếu 52 lớp trên MI50 (`grouped`): tái sử dụng KV prefix qua 2 vòng SWA ring (`4120 → 4136` token) khớp 100% đầu ra và giảm TTFT từ `21,3 s` xuống `227,4 ms`.

- **Prefill trên MI50 (`P9-03` + `P12-01`)**: **`597,12 tok/s`** ở 512 token (A/B `+10,65%` nhờ GEMM XOR-swizzle 0 bank conflict). Với `--adaptive-split-k` (FlashAttention-2), full prompt đạt **`519,81 tok/s`** ở `8K`, **`446,71 tok/s`** ở `32K` (nhanh hơn `llama.cpp` **`1,37×`**), **`278,39 tok/s`** ở `128K` và needle recall **`9/9` (`100%`)** ([P9-03/04](docs/tickets/P9-long-context-attention.md), [P12-01](docs/results/p12-01-gemm-prefill-mi50.json)).
- **Khởi động target từ NVMe (`P12-04`)**: `warm_sha` **`6,76 s`** (`12,6×` so với `84,96 s` cũ), `warm_no_sha` **`2,72 s`**, `cold --direct-io` **`9,93 s`** (`1,65 GB/s` = 92% trần NVMe `/mnt/skhynix`) ([p12-04-load-mi50.json](docs/results/p12-04-load-mi50.json)). [Hướng dẫn đo lại](docs/BUILD.md#đo-khởi-động-và-prefill).
- **Decode grouped & KV global Q4 mặc định (`--kv-mode q4`, `P4`/`P9-02`)**: **`43,9–44,1 tok/s`** ở ngữ cảnh ngắn, **`36,79 tok/s`** ở `64K` và **`12,75 tok/s`** ở `1M` với `--adaptive-split-k` (`18.654 MiB` VRAM, tiết kiệm `9.152 MiB` so với `fp16` `27.806 MiB`, giữ nguyên 39 lớp local SWA FP16; vẫn có thể truyền `--kv-mode fp16` khi cần).
- **L1 HBM2 Session Cache & Coalesced PCIe DMA (`P11-01..03`)**: bật qua `--kv-cache-vram-mib`; `8K` L1 **`0,495–0,572 ms`** (kernel D2D `726,75 GB/s`), `8K` L2 RAM **`9,86 ms`** (`11,75 GB/s`, `3,06×` nhanh hơn `30,16 ms` cũ), `128K` L1 **`2,483 ms`** vs L2 **`53,890 ms`** (**`21,7×`**), toàn bộ `cache_exact=true` ([p11-02-03-vram-cache-mi50.json](docs/results/p11-02-03-vram-cache-mi50.json)).

Chạy nhanh trên MI50 (sau khi build `build-native-hip`, mặc định `--mode grouped --kv-mode q4`):

~~~sh
uv run --no-project --with tokenizers==0.23.3 python tools/chat.py --interactive --max-tokens 64
~~~

Các hạng mục đã xong: hoàn thành **Target P0–P4 (55/55 ticket)** theo chuẩn Meta QAT gốc (bỏ qua đối chứng Unsloth Q4_K theo chỉ đạo người dùng), **DFlash-2 tùy chọn (`P5`, 8/8 ticket)**, **Profiling (`P6-01`)** và **LoRA tùy chọn trên MI50 (`P7`, 5/5 ticket)** — tổng **69/70 ticket** ở giai đoạn nền tảng (`P6-02` chủ động giữ đóng sau kết luận của `P6-01` rằng chi phí điều phối chỉ còn ~2,8 ms/tok < 9%). **Các thử nghiệm tối ưu MI50 (`P8`–`P19`)** được theo dõi trong [Lộ trình tối ưu MI50](docs/MI50_OPTIMIZATION_ROADMAP.md).

- **DFlash-2 W4A16** bật bằng `--assistant .local/glimmer-assistant.mi50 --draft-block adaptive`. Gateway hỗ trợ LoRA trên target khi chạy greedy. Với sampling non-greedy, target tự sinh token. Từ `c722bf8`, target xác minh draft theo lịch attention của decode từng token sau khi phát hiện FA2 verify làm lệch token thứ ba ở 256K. FA2 vẫn dùng cho prefill. Các số đo [P10-06](docs/results/p10-06-verify-gemm16-fa2v-mi50.json) và [P10-07](docs/results/p10-07-dflash-quickwins-mi50.json) có trước bản sửa.
- **[Probe P14 ở 128K và 256K](docs/results/mi50-p14.md)** cho thấy lookup, DFlash-2 và hybrid đều khớp 64 token greedy với target sau sửa. Probe chỉ nạp 2.048 ID cuối trên KV tổng hợp và sinh chuỗi lặp. Chưa đủ dữ liệu để chọn mặc định cho coding thực tế. [Cách đo lại](docs/BUILD.md#so-sánh-speculative-decode-ở-128k-và-256k).

- **Gateway OpenAI-compatible cho coding agent (`tools/server.py`)**: `/v1/chat/completions`, `/v1/responses`, `/v1/models` kiểm chứng bằng `openai` SDK (error envelope chuẩn, `tool_choice`, `stop`, `json_object`/`json_schema`, `prompt_cache_key` tùy ý, `--allow-anonymous`, CORS). Kèm **dashboard giám sát trực tiếp** tại `http://127.0.0.1:8000/dashboard` (request, DFlash-2, KV cache L1/L2, telemetry MI50 và RAS ECC) — xem [SESSION_CACHE.md](docs/SESSION_CACHE.md).

| Muốn làm gì? | Bắt đầu ở đâu? |
|---|---|
| Build, chạy test hoặc kiểm mẫu thật | [Hướng dẫn chạy](docs/BUILD.md) |
| Xem code hiện có và thiết kế dự kiến | [Kiến trúc](docs/ARCHITECTURE.md) |
| Chọn việc tiếp theo và ghi bằng chứng | [Bảng tiến độ](docs/tickets/README.md) |
| Xem thứ tự triển khai và cách đo | [Kế hoạch P0–P19](docs/IMPLEMENTATION_PLAN.md) |
| Lộ trình tối ưu phần cứng MI50 (`P8`–`P19`) | [Tối ưu MI50 P8–P19](docs/MI50_OPTIMIZATION_ROADMAP.md) |
| Tối ưu một coding agent, đo sửa prompt và decode 128K–256K | [P14](docs/MI50_SINGLE_AGENT_OPTIMIZATION_PLAN.md) · [Kết quả MI50](docs/results/mi50-p14.md) |
| Attention và verify ở ngữ cảnh dài, lịch segment bất biến theo batch | [P15](docs/MI50_LONG_CONTEXT_PLAN.md) · [Kết quả MI50](docs/results/mi50-p15.md) |
| Đo FA2, GEMM và decode tới 1M trên MI50 | [P16](docs/tickets/P16-long-context.md) · [Kết quả](docs/results/mi50-p16.md) |
| Triển khai tối ưu context dài sau P16 | [Kế hoạch P17](docs/MI50_P17_OPTIMIZATION_PLAN.md) · [Checklist](docs/tickets/P17-long-context.md) · [Kết quả](docs/results/mi50-p17.md#nghiệm-thu-p17-07) |
| Giảm độ trễ cho coding agent | [Kế hoạch P18](docs/MI50_P18_OPTIMIZATION_PLAN.md) · [Kết quả](docs/results/mi50-p18.md) |
| Giảm prefill khi sửa cuối prompt | [Kế hoạch P19](docs/MI50_P19_OPTIMIZATION_PLAN.md) · [Số đo](docs/results/mi50-p19.md) |
| Quyết định kiến trúc (`ADR-0001`..`ADR-0003`) | [Chỉ mục ADR](docs/adr/README.md) |
| Đối chiếu tốc độ & điểm nghẽn với `llama.cpp` | [Benchmark vs llama.cpp](docs/BENCHMARK_VS_LLAMACPP.md) |

**LoRA tùy chọn** · [P7](docs/tickets/P7-adapters.md) và [P8-04](docs/tickets/P8-decode-and-lora.md#p8-04) đã kiểm SHA-256 trên host (`lora-test`), tích hợp HIP và tối ưu Split-K v2 FP32 đa-CU cho ba adapter `AtomicChat`, `mrfakename` và `meepen` qua `--adapter` / `--adapter-strength` (mặc định `off`). Trên MI50 (`off=44,12 tok/s`), overhead rank-8 `meepen` giảm **`4,30×`** (`+26,35% → +6,13%`, **`41,57 tok/s`**), `AtomicChat` `42,90 tok/s` (`+2,84%`), `mrfakename` `42,71 tok/s` (`+3,30%`) ([p8-04-lora-eval-mi50.json](docs/results/p8-04-lora-eval-mi50.json)). Đổi adapter hoặc strength sẽ đổi khóa prefix/graph. Khi chạy cùng DFlash-2, chỉ target áp dụng LoRA và quyết định token được chấp nhận. Các số đo phía trên dành cho từng chế độ riêng.

Chạy gateway với DFlash-2 và một adapter uncensored đã cài đặt (ví dụ `meepen`) trên localhost:

```sh
unset HSA_OVERRIDE_GFX_VERSION
.venv/bin/python -m tools.server --allow-anonymous --host 127.0.0.1 \
  --assistant .local/glimmer-assistant.mi50 --draft-block adaptive \
  --adapter meepen --adapter-strength 1 --temp 0
```

Đặt `temperature=0` trên request để dùng DFlash-2. Với sampling non-greedy, target vẫn áp dụng adapter. Dùng `muse-run --bench-dflash` để so sánh token với target dùng cùng adapter. Chế độ `--assistant ... --bench` trả `greedy_exact_match: null` khi chưa đối chiếu.

Từ gốc repo, dùng Python 3.10 trở lên để xem checklist mà không cần cài NumPy, ROCm hay tải model.

~~~sh
python3 -m tools.progress
python3 -m tools.progress --phase P0
~~~

Xem [ADR-0001](docs/adr/ADR-0001-grouped-only-architecture.md) cho số đo tại thời điểm chốt **`grouped` + Global Q4 KV mặc định** (`v_dot4_i32_i8`, `29,3–29,9 tok/s` decode, `24,52 TOPS` / `380,9 tok/s` prefill tại M=128) và loại bỏ hoàn toàn code/test của `meta`, `bf16_lut`, `grouped_row` và `row_split_meta`. Các báo cáo lịch sử đã đo được lưu nguyên tại [docs/results/](docs/results/).
