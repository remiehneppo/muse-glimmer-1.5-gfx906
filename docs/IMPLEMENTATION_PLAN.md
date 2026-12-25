# Kế hoạch triển khai

Ưu tiên target text trên một MI50 32 GiB, batch một người dùng. [Kiến trúc](ARCHITECTURE.md) quy định dữ liệu và số học. [Bảng tiến độ](tickets/README.md) tổng hợp checklist của từng giai đoạn. Cập nhật các ô và bằng chứng tại ticket tương ứng.

## Nguồn trọng số cố định

- **P0–P4** dùng `meta-models/Muse-Glimmer-1.5-30B-INT4` (W4A8) cho target chạy độc lập.
- **P5** nạp thêm `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` (W4A16) để đề xuất token. Target xác minh kết quả.

Dùng đúng [revision đã ghim](ARCHITECTURE.md) của từng model. Chỉ repack, không lượng tử lại trọng số. Nghiệm thu bằng cách đảo layout và so bit mã INT4, scale và offset với checkpoint gốc.

P7 thử adapter rời trên target, giữ nguyên hai checkpoint và định dạng `.mi50` v1.

## Lộ trình

Bảng mô tả mục tiêu nghiệm thu. Các bước độc lập có thể triển khai song song theo phụ thuộc từng ticket. [Mã hiện có](ARCHITECTURE.md) cho phép kiểm mẫu và chuẩn CPU trước khi có MI50. [P0-05](tickets/P0-foundation.md#p0-05) cần hoàn tất trước khi lấy mốc phần cứng.

| Giai đoạn | Kết quả cần đạt |
|---|---|
| P0 · Nguồn và thiết bị | Ghim và kiểm checkpoint, tokenizer. Chạy probe GPU trước benchmark. Có thể làm P1 trên CPU trong lúc chờ card |
| P1 · Converter và chuẩn CPU | Đảo được toàn bộ layout, bảo toàn bit, có chuẩn projection và trace theo lớp. Thử định dạng trong RAM trước khi khóa ABI |
| P2a · Microbenchmark | Có kernel tham chiếu, GEMV W4A8 và báo cáo đúng/sai trước khi đo tốc độ |
| P2b · Autotuner | So layout, reduction, specialization và fusion FFN trên gfx906. Giữ cấu hình tốt cho decode |
| P2c · Prefill | Đo small-M và GEMM, chốt ngưỡng dispatch, layout và phiên bản file sau khi tính cả VRAM |
| P3a · Graph | Chạy 52 block với KV FP16, kiểm GQA dùng chung tile và trace từng lớp |
| P3b · Sinh token | CLI, LM head, greedy và sampling trên GPU. Đo target độc lập với prefix cache tắt |
| P3c · Phiên | Tái dùng prefix trước khi tích hợp drafter. Đo TTFT, giảm đồng bộ, thử HIP Graphs nếu cần |
| P4 · Context dài | So KV global Q4 với FP16. Công bố context lớn nhất đã chạy đạt cả chất lượng và giới hạn VRAM |
| P5 · DFlash-2 | Chỉ bật drafter nếu tăng tốc toàn chu kỳ và xác minh đúng token |
| P6 · Tùy chọn | Thử persistent kernel khi profiler xác nhận chi phí điều phối còn lớn. Đánh giá trên target độc lập, không cần hoàn thành DFlash-2 |
| P7 · LoRA tùy chọn | Kiểm ba adapter trên CPU, tích hợp vào target và so A/B trên MI50. Có thể bắt đầu kiểm nguồn ngay sau P0-02, độc lập với P5 và P6 |

**Ngoài phạm vi hiện tại** gồm tự lượng tử hoặc huấn luyện lại trọng số, W4A4/W3A8/W2A8, multi-GPU, CPU offload, vision, GGUF tổng quát, nhiều kiến trúc model và continuous batching nhiều người dùng. Hoãn HTTP server đến khi engine ổn định. Chỉ xem xét assembly thủ công nếu có bằng chứng hạn chế từ compiler HIP.

## P7 · Thử ba adapter LoRA

Quyết định ngày 25/12/2026 giữ Meta INT4 gốc làm chuẩn, nạp riêng từng adapter khi suy luận. Mặc định tắt. Giữ đủ ba ứng viên để so sánh. [Checklist P7](tickets/P7-adapters.md) theo dõi triển khai. [Manifest](results/p7-adapters.json) ghi tên tệp, revision, dung lượng và SHA-256. Chỉ dùng tệp adapter độc lập trong mỗi repo.

| Nguồn đã ghim | Định dạng | Rank | Phạm vi | Byte trọng số |
|---|---|---:|---|---:|
| [AtomicChat](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/tree/e7a89419e5ef0e888720dd2eca9c7e76fdbfb9a2) | GGUF FP32 | 1 | o_proj, down_proj và embedding | 8.624.800 |
| [mrfakename](https://huggingface.co/mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF/tree/765cb7ae2727d12af19b7b1ab97ff3bab1cf8e64) | GGUF FP32 | 2 | o_proj và down_proj | 15.563.232 |
| [meepen Heretic V2](https://huggingface.co/meepen/Muse-Glimmer-1.5-30B-heretic-v2-lora/tree/e4092260f28f795d9a9f68b91c160e264e355a98) | PEFT Safetensors FP32 | 8 | o_proj và down_proj | 62.224.320 |

Cả ba có cặp tensor cho hai phép chiếu trên 52 lớp. Header phù hợp về kích thước. Cấu hình meepen khai báo base Muse-Glimmer-1.5-30B, chưa xác nhận hiệu quả trên bản INT4 QAT. Số đo do nhà phát hành công bố và lượt tải repository không thay thế phép đo trong dự án.

[Loader CPU](BUILD.md#kiểm-lora-trên-cpu) đã đối chiếu phần hiệu chỉnh của từng module với GGML hoặc PEFT. [Đã chạy 52 lớp trên CPU](results/p7-trace.json) cho 12 cấu hình trên ba chuỗi cố định ở hệ số 0,75. Ưu tiên giữ đầu vào FP32 cho LoRA khi triển khai HIP. Còn kiểm trên MI50, kiểm KV thật sau khi chuyển adapter và đánh giá trên tập độc lập.

**Ma trận A/B** gồm 4 trạng thái (tắt, AtomicChat, mrfakename, meepen) × 3 nhánh (`meta`, `bf16_lut`, `grouped`). Dùng cùng prompt, tokenizer, seed, chế độ reasoning, KV và stack. Tắt drafter và prefix cache khi đo mốc. Chạy kiểm cache ở bộ thử riêng.

1. So từng trạng thái với `meta` tắt adapter để báo thay đổi tổng thể. Dùng cùng chuỗi token khi đo sai lệch logits, KL và PPL.
2. Giữ cùng adapter và hệ số, so từng nhánh với `meta` tương ứng để tách sai số kernel. Giữ cùng nhánh, so bật với tắt để đo chi phí adapter.
3. Đánh giá khả năng trả lời, độ chính xác và tỷ lệ từ chối trên tập độc lập, tách theo ngôn ngữ và tác vụ. Đo TTFT, token/s, p50/p95 và VRAM trên cùng MI50. Chưa chọn adapter mặc định hay merge vào W4.

## Benchmark và kiểm tra hồi quy

Quyết định ngày 25/12/2026 giữ cả ba nhánh W4A8 qua giai đoạn đo trên MI50. `meta` là chuẩn làm tròn BF16, `grouped` là đường dot INT32 và `bf16_lut` là đường bảng tra 16 mức. Giữ chung artifact v1. Dùng `meta` làm chuẩn duy nhất khi so sai số và tốc độ. Chỉ chọn kernel mặc định sau khi đo trên cùng MI50, cùng driver, cùng dữ liệu. Số đo CPU không dùng để chọn kernel GPU.

[Quy trình muse-bench](BUILD.md#so-ba-nhánh-gemv) hiện bao phủ GEMV M=1 trên năm shape. Xác minh phép tính của từng nhánh trước khi đo. Với grouped, kiểm chính xác từng dot INT32 trước khi áp offset và scale để phát hiện lỗi bị triệt tiêu ở cuối hàng. Ghi độ lệch so với meta ở cột riêng, đặc biệt cho grouped. Khi có graph GPU, chạy lại các fixture P1 và tập đánh giá độc lập để đo tác động lên logits, PPL và tốc độ toàn chu kỳ. Không tự chọn nhánh theo thời gian của một phép chiếu.

| Phạm vi | Phép đo bắt buộc khi có thành phần tương ứng |
|---|---|
| Thiết bị | hardware, bandwidth, dot4, launch rỗng và copy. Lưu log probe làm mốc trên từng stack |
| Kernel | unpack, activation, GEMV, GEMM, attention. Đo thời gian, GB/s theo byte layout, TOPS logic theo 2MNK cho projection, VGPR, SGPR, LDS, scratch và spill |
| Graph | FFN, block và cả 52 lớp. Ghi latency từng phần, số launch, khoảng trống GPU, peak VRAM và sai số so với chuẩn |
| Ứng dụng | Prefill, decode, TTFT lạnh và khi nối prefix, tok/s, số token thực sự xử lý, token/J nếu đo được năng lượng, chất lượng và thời gian toàn chu kỳ draft/verify |

Lưu báo cáo JSON theo revision, thiết bị, stack, shape, context, layout và chế độ KV. Giữ kernel đơn giản làm chuẩn số học và bản tốt đã đo làm mốc tốc độ. Chốt ngưỡng sai số và mức dao động thời gian từ các lần chạy lặp trước khi tuning. Loại mọi cấu hình sai số học. Khi p50 hoặc p95 xấu hơn mốc quá ngưỡng, đo lại xen kẽ cùng điều kiện và giữ mặc định cũ nếu xác nhận hồi quy. Profile không khớp phải dùng đường dự phòng đã kiểm.

## Đối chứng

Giữ Unsloth Q4_K trong lịch sử ở commit trước khi chuyển hướng. Mở riêng để dùng loader, fixture và benchmark cũ. Chạy từ gốc repo với working tree đích chưa tồn tại.

~~~sh
git worktree add --detach ../mi-kernel-q4k d3b1ba88da71ab3e3f9ad34348f6b218cf10b6d2
~~~

Làm theo `docs/BUILD.md` trong worktree đó. Đối chứng này chưa được nghiệm thu trên MI50. So cùng GPU, prompt, ID, context, giới hạn sinh và chế độ KV. So từng backend với chuẩn riêng để tìm lỗi triển khai. Khi so chất lượng giữa checkpoint, dùng cùng tập đánh giá và kiểm tra tokenizer trước.

## Quy trình nghiệm thu

1. Ghi revision code, hash dữ liệu, compiler, driver, GPU, xung, nhiệt độ và cấu hình. Tách tập tuning và holdout. Chốt ngưỡng chất lượng trước khi mở holdout.
2. Kiểm tuyệt đối mã, bit scale/offset, tổng nhóm và dot INT32. Với output FP32 đo sai số L2 tương đối và sai số tuyệt đối cực đại, dùng sai số tuyệt đối khi chuẩn bằng 0. So riêng logits với chuẩn Meta, báo PPL, cosine, top-1, top-5 và vị trí lệch đầu tiên. Chấm thêm code, tiếng Việt và tool calling.
3. Benchmark cùng đầu vào sau warm-up, xen kẽ các biến thể, ghi số lần và p50/p95. Tách thời gian convert, tải, TTFT, prefill, decode, peak VRAM và điện năng nếu đo được. Báo GB/s theo byte thực của layout. Đo cả thời gian toàn bước gồm A8, KV, lm_head và chọn token.
4. Chỉ đổi mặc định khi đạt ngưỡng chất lượng và cải thiện thời gian hoặc bộ nhớ theo workload đã chốt. Ghi log và giới hạn còn lại vào ticket. Không dùng peak lý thuyết hoặc kết quả cross-compile làm số đo runtime.
