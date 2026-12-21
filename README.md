# MI-Kernel

Thiết kế engine HIP độc lập cho Muse-Glimmer-1.5-30B-UD-Q4_K_XL trên một AMD MI50 32GB (gfx906). Ưu tiên giảm thời gian đến token đầu, tăng tốc decode và tiết kiệm VRAM cho một người dùng. Giữ model trên GPU.

**Bản thử nghiệm C++20/HIP** — [Tiến độ](docs/PROGRESS.md) · [Build và chạy](docs/BUILD.md) · [Bằng chứng kiểm tra](docs/VERIFICATION_CHECKLIST.md#offline). Đã build và link engine cho gfx906 bằng ROCm 7.14.0-3. Có loader GGUF cố định, lịch 52 block, greedy, CLI ID/text, benchmark và hai chuẩn NumPy. Chưa nghiệm thu trên MI50. Không công bố tốc độ, chất lượng toàn model hay mức hỗ trợ runtime từ kết quả cross-compile.

~~~sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure
build/muse-check
~~~

Các lệnh trên chạy được khi chưa có card. [Hướng dẫn HIP](docs/BUILD.md#cross-compile-gfx906) tạo thêm muse, muse-probe và muse-kernel-test. Frontend và fixture dùng [gói Python đã ghim](requirements.txt).

**Quyết định nghiên cứu** — Đưa [T08](docs/tickets/T08-repack.md) lên trước GEMV và GEMM. FFN chiếm 78,2% byte weight đọc mỗi bước decode và 82,4% phép tính projection khi prefill. So Q4_K gốc với layout 148 B trên cả hai đường rồi mới chốt loader. Dùng chung attention online và ring đủ chỗ ghi một chunk. Chốt FP16 trước, thử Q8_0 global rồi Q8_0 toàn bộ. Core sở hữu loader, lịch 52 block, cache và sampler. llama.cpp, GGML và Furnace chỉ phục vụ đối chứng ngoài tùy chọn. Thử host, bộ AMD 7.14.0 tối thiểu rồi 6.4.3. MI50 có trong bảng thông số 7.14.0, nằm ngoài ma trận hỗ trợ chính thức.

**Ưu tiên chất lượng** — Giữ Q4_K gốc và activation INT8 nhóm 32. [Loại W4A4 khỏi cả thử nghiệm và phát hành](docs/adr/0002-q4k-w4a8.md). Tối ưu lịch lệnh trước. Sau khi đo toàn model, xét [persistent kernel FFN](docs/tickets/T26-persistent.md) và [prefix cache trong phiên](docs/tickets/T27-prefix.md) theo nút thắt thực tế.

| Đọc theo thứ tự | Mục đích |
|---|---|
| [Nghiên cứu](docs/RESEARCH.md) | Nguồn, mô hình, ISA và giới hạn băng thông |
| [ROCm và MI50](docs/ROCM_MI50.md) | Nguồn AMD, giới hạn build và ma trận kiểm thử |
| [Kiến trúc](docs/ARCHITECTURE.md) | Luồng dữ liệu và quyết định kỹ thuật |
| [Layout Wave64](docs/adr/0006-wave64-layout.md) | Repack khi nạp, giữ nguyên GGUF và điều kiện tạo cache ngoại tuyến |
| [Đặc tả kernel](docs/KERNEL_SPEC.md) | K01–K21 và đối chiếu numerical |
| [Benchmark](docs/BENCHMARK.md) | Quy tắc so sánh và nghiệm thu |
| [Kế hoạch](docs/IMPLEMENTATION_PLAN.md) | 21 ticket chính, 7 tùy chọn |
| [Ticket](docs/tickets/README.md) · [Checklist](docs/VERIFICATION_CHECKLIST.md) | Triển khai và lưu bằng chứng |

```mermaid
flowchart LR
    GGUF --> Loader[Chỉ mục cố định và layout theo tensor]
    Loader --> Core[MI-Kernel · HIP gfx906]
    Text --> Tokenizer --> Core
    Core <--> KV[Ring local và global KV]
    Core --> Greedy --> Tokenizer
```

| Chỉ số | Mục tiêu thử nghiệm | Đã đo |
|---|---:|---|
| Decode batch 1, 8K | 40–50 tok/s | Chưa |
| Prefill 512 | 400–500 tok/s, thăm dò 600 | Chưa |
| Prefill 2K/8K | Giảm warm TTFT ≥3% khi chọn tối ưu | Chưa |
| KV FP16, Q8_0 global và toàn bộ | 8K, 32K, 128K · đo peak và tốc độ | Chưa |

[Phạm vi nghiên cứu](docs/research/outline.yaml) · [Dữ liệu cần thu](docs/research/fields.yaml) · [Nghiệm thu trên holdout đã tách](docs/BENCHMARK.md#release)
