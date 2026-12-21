# MI-Kernel

Thiết kế engine HIP độc lập cho Muse-Glimmer-1.5-30B-UD-Q4_K_XL trên một AMD MI50 32GB (gfx906). Ưu tiên giảm thời gian đến token đầu, tăng tốc decode và tiết kiệm VRAM cho một người dùng. Giữ model trên GPU.

**Trạng thái** — Đã đối chiếu [731 tensor](muse-glimmer-ud-q4_k_xl-tensors.csv) với header GGUF và kiểm ba mẫu tokenizer offline. Đã đo sai số CPU trên K/V block 0 với tám ID và [kiểm repack 148 B](docs/RESEARCH.md#layout-ffn) trên bốn hàng FFN thật với activation tổng hợp. Bộ AMD ROCm 7.14.0-3 đã biên dịch probe thành ELF gfx906 Wave64 có dot4 và dot2, link được HIP. Chưa hash toàn file, build engine hoặc chạy trên card. Bắt đầu song song [T00 môi trường](docs/tickets/T00-environment.md) và [T03 mẫu CPU](docs/tickets/T03-fixtures.md).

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
