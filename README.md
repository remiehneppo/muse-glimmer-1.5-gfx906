# MI-Kernel

Dự án phát triển engine suy luận văn bản cho **Muse Glimmer 1.5 30B trên một AMD Instinct MI50 32 GiB (gfx906)**. Trọng số nền là QAT chính thức của Meta. Khi đổi layout cho Wave64 phải giữ nguyên mã INT4, scale và offset. Target dùng W4A8, assistant DFlash-2 tùy chọn dùng W4A16.

**Đã triển khai và kiểm chứng engine HIP C++20 native chạy trọn 52 lớp trên MI50 32 GiB (`muse-run`, `tools/chat.py`, `--serve`/`--interactive`).** Đối chiếu 52 lớp với chuẩn Meta (`bf16_lut`, FP16 KV): `vi` đạt `top1 = 1,0`, `cosine = 0,99686`, `ppl = 24,35`; `code` đạt `top1 = 1,0`; `tool` đạt `top1 = 0,956`; tái sử dụng KV prefix qua 2 vòng SWA ring (`4120 → 4136` token) khớp 100% đầu ra và giảm TTFT từ `21,3 s` xuống `227,4 ms`.

- **Nhánh `grouped` (`v_dot4_i32_i8`)**: đạt **29,3–29,9 tok/s decode** (kernel fusion + HIP Graphs, ~33,5–34,0 ms/tok), **380,9 tok/s prefill** tại M=128 (**367,3 tok/s** tại M=256) và tiêu thụ **14,2 GiB / 32 GiB VRAM** ở context 8K.
- **KV global Q4 (`--kv-mode q4`, P4)**: nén 13 lớp global còn 20 B/nhóm 32 (giữ nguyên 39 lớp local SWA FP16), hỗ trợ từ **8K đến 1M (1.048.576 token)** trên MI50 32 GiB (`1M Q4 = 18.654 MiB`, tiết kiệm `9.152 MiB` so với `fp16` `27.806 MiB`, đạt `2,42 tok/s` tại `pos=1.048.500`; truy hồi 3/3 kim đầu/giữa/cuối vượt cửa sổ SWA 2048 trên `4.463` token).

Chạy nhanh trên MI50 (sau khi build `build-native-hip`):

~~~sh
uv run --no-project --with tokenizers==0.23.3 python tools/chat.py --interactive --mode grouped --kv-mode q4 --max-tokens 64
~~~

Các hạng mục đã xong: hoàn thành **Target P0–P4 (55/55 ticket)** theo chuẩn Meta QAT gốc (bỏ qua đối chứng Unsloth Q4_K theo chỉ đạo người dùng), **DFlash-2 tùy chọn (`P5`, 8/8 ticket)**, **Profiling (`P6-01`)** và **LoRA tùy chọn trên MI50 (`P7`, 5/5 ticket)** — tổng **69/70 ticket** (tất cả ticket thực thi đều đã xong; riêng `P6-02` persistent kernel chủ động giữ đóng sau kết luận của `P6-01` rằng chi phí điều phối chỉ còn ~2,8 ms/tok < 9%).

- **DFlash-2 W4A16 tùy chọn (`--assistant .local/glimmer-assistant.mi50`)**: giữ target đơn làm mặc định cho mọi prompt chung; khớp greedy **100%** qua cả biên ring SWA-2048 ([p5-dflash-parity-mi50.json](docs/results/p5-dflash-parity-mi50.json)) và đạt **56,53 tok/s** ở `block=16` (**2,08×**) và **54,31 tok/s** ở `block=8` (**2,00×**) trên sinh mã Python so với `27,15 tok/s` target đơn; tiếng Anh `block=8` đạt **27,98 tok/s** nhỉnh hơn `27,64 tok/s` standalone (`3,26` tok/chu kỳ), còn tiếng Việt (`19,93` vs `27,83 tok/s`) dùng target đơn nhanh hơn ([p5-dflash-bench-mi50.json](docs/results/p5-dflash-bench-mi50.json)).

| Muốn làm gì? | Bắt đầu ở đâu? |
|---|---|
| Build, chạy test hoặc kiểm mẫu thật | [Hướng dẫn chạy](docs/BUILD.md) |
| Xem code hiện có và thiết kế dự kiến | [Kiến trúc](docs/ARCHITECTURE.md) |
| Chọn việc tiếp theo và ghi bằng chứng | [Bảng tiến độ](docs/tickets/README.md) |
| Xem thứ tự triển khai và cách đo | [Kế hoạch P0–P7](docs/IMPLEMENTATION_PLAN.md) |

**[FFN từ residual đến residual](docs/BUILD.md#ffn-từ-residual-đến-residual)** · Trên [18 vị trí kiểm thử CPU](docs/results/p2b-ffn-cpu.jsonl), sai số L2 tương đối lớn nhất của grouped so với Meta là 1,239%. Trên MI50 ([p2b-ffn-mi50.jsonl](docs/results/p2b-ffn-mi50.jsonl)), bản 6 launch gộp đạt `470,9 us` p50 (`grouped`) so với `537,7 us` khi tách 10 launch.

**[Prefix phiên](docs/tickets/P3c-runtime.md#p3c-01)** · Đã nối `PrefixState` với KV GPU trong `MuseEngine` và xác minh cả 5 kịch bản (nối, trùng `0,06 ms`, rút ngắn, phân nhánh và qua 2 vòng SWA ring >4096 token) ở [p3c-prefix-reuse-mi50.json](docs/results/p3c-prefix-reuse-mi50.json).

**LoRA tùy chọn** · [P7](docs/tickets/P7-adapters.md) đã hoàn tất từ kiểm SHA-256/trace 52 lớp CPU ([p7-trace.json](docs/results/p7-trace.json)) đến tích hợp HIP và đánh giá 12 cấu hình trên MI50 cho ba adapter `AtomicChat` (`8,21 MiB`), `mrfakename` (`14,83 MiB`) và `meepen` (`59,31 MiB`) qua `--adapter` / `--adapter-strength`. Mặc định giữ Meta INT4 gốc (`off`). Trên MI50, kiểm parity ([p7-lora-parity-mi50.json](docs/results/p7-lora-parity-mi50.json)) xác nhận `strength=0` và tắt về `off` khớp tuyệt đối baseline, chuyển nóng `< 1,1 ms`, khóa prefix/graph tự hủy khi đổi adapter, DFlash-2 tách biệt hoàn toàn; nhánh `grouped` đạt `28,26` / `27,85` / `25,07 tok/s` (`off = 29,32 tok/s`, [p7-lora-eval-mi50.json](docs/results/p7-lora-eval-mi50.json)).

Từ gốc repo, dùng Python 3.10 trở lên để xem checklist mà không cần cài NumPy, ROCm hay tải model.

~~~sh
python3 -m tools.progress
python3 -m tools.progress --phase P0
~~~

Xem [hướng dẫn converter CPU](docs/BUILD.md#converter-cpu) để tạo và kiểm artifact `.local/glimmer-target.mi50`. Xem [cách chạy trace](docs/BUILD.md#trace-cpu-52-lớp), [sai lệch grouped](docs/results/p1-trace.json) và [đối chiếu BF16 LUT](docs/results/p1-bf16-lut.json).

[Autotuner GEMV](docs/BUILD.md#autotuner-gemv-gfx906) lập 120 ca đo cho năm shape và đã tạo profile trên MI50 ([profiles/gfx906/muse-glimmer-1.5-30b.json](profiles/gfx906/muse-glimmer-1.5-30b.json), 5/5 hit không fallback). [Kiểm layout W4 trên MI50](docs/results/p2b-layout-mi50.json) xác nhận một bản sao `mi50-v1` thắng cả `row_split_meta` khi quét vocab (`1024,0 us` vs `1170,4 us`) mà không tốn thêm VRAM.

**Giữ cả ba nhánh `meta`, `grouped` và `bf16_lut` để đối chứng chất lượng và tốc độ.** Trên MI50, `grouped` nhanh vượt trội ở cả GEMV/decode (`29,3–29,9 tok/s` vs `14,3 tok/s` của `bf16_lut`) lẫn GEMM prefill (`24,52 TOPS`, `380,9 tok/s` ở M=128). Kết quả chi tiết được lưu trong [docs/results/](docs/results/).
