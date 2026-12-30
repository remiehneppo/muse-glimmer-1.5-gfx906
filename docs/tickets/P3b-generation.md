# P3b · Sinh token và đối chứng

[Bảng tiến độ](README.md) · [Kiến trúc](../ARCHITECTURE.md) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Có mốc target độc lập, tắt prefix cache và drafter. Dùng chung prompt, tokenizer và chế độ đo.

## P3b-01

**Final norm và LM head**

Phụ thuộc: P3a-09

- [x] Chuẩn hóa cuối, A8, chiếu 202048 logits rồi áp multiplier và softcap.
- [x] Prefill chỉ chiếu vị trí cuối khi được phép. Xuất đủ vị trí khi chấm PPL và verify.
- [x] So logits cuối với hàng tương ứng của đường đầy đủ và fixture Meta.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [lm_head_kernels.hpp](../../src/lm_head_kernels.hpp), [muse-lm-head](../results/p3b-lm-head-mi50.json) (1689,7 µs p50) và [engine.hpp](../../src/engine.hpp) đối chiếu logits 52 lớp đầy đủ trên `vi` (`last_top1=[25794, 25794]`, cosine 0,99686) và `code` (`last_top1=[368, 368]`, cosine 0,99619).

## P3b-02

**Greedy GPU**

Phụ thuộc: P3b-01

- [x] Gộp projection với argmax cục bộ sau softcap, giảm toàn cục và chỉ trả ID.
- [x] Kiểm hòa giữa hai tile, toàn số âm và giá trị bão hòa. Khi hòa chọn ID nhỏ nhất.
- [x] So từng ID với argmax logits đầy đủ. Đo byte D2H và thời gian chọn token.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [muse-lm-head](../results/p3b-lm-head-mi50.json) qua cả 3 edge case (hòa tile ưu tiên ID nhỏ hơn, toàn âm, bão hòa ±20), khớp ID tuyệt đối (52810) với full logits, giảm D2H từ 808.192 B xuống 4 B (2301,4 µs p50); `logits_argmax_stage1` + `greedy_stage2` chạy trực tiếp trong `muse-run`.

## P3b-03

**Sampling GPU**

Phụ thuộc: P3b-01

- [x] Đồng bộ mặc định sampling của CLI và gateway với `generation_config.json` của Meta (temperature 1.0, top-k 64, top-p 0.95). Kiểm tra ghi đè greedy ở cả hai API trong `test_meta_sampling_defaults_and_greedy_override`.
- [x] Với `top_k=0`, xác định chính xác ngưỡng Top-P theo logit và ID, kiểm tra hai logit cùng bin cũ và đồng điểm bằng [test HIP](../../tests/spec_sampling.hip.cpp).
- [x] Giữ RNG trên GPU. Áp temperature, top-k và top-p theo cấu hình hỗ trợ. Dùng đủ logits khi cần.
- [x] So tập ứng viên, xác suất chuẩn hóa và lựa chọn với cùng số ngẫu nhiên. Kiểm k=1, cấu hình sai và reset seed.
- [x] Kiểm tái lập cùng seed, so phân phối trên nhiều mẫu với ngưỡng thống kê định trước và báo rõ mode chưa hỗ trợ.

Bằng chứng: 26/12/2026 · MI50 32 GiB · `topk_stage1` + `topk_topp_sample_stage2` ([sampling_kernels.hpp](../../src/sampling_kernels.hpp)) giữ trạng thái xorshift64* trên GPU (4 B D2H cho `k <= 64`, fallback đầy đủ cho `k > 64`). `muse-run --verify-chunking` kiểm `top_k=1` khớp greedy, cấu hình âm bị từ chối và lặp lại cùng seed 906 cho chuỗi ID giống hệt nhau.

## P3b-04

**CLI và vòng sinh**

Phụ thuộc: P0-03, P3b-02, P3b-03

- [x] Kiểm dừng EOS/EOT, giới hạn và prompt quá dài bằng callback trên host.
- [x] Kết nối CLI text/ID với tokenizer và engine. Kiểm ID sai, prompt rỗng, reset và giới hạn context.
- [x] So text và chuỗi ID tương ứng trên GPU, sinh nhiều lượt và kiểm mã thoát khi lỗi.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [muse-run](../../src/muse_run.hip.cpp) và [chat.py](../../tools/chat.py) kết nối `tokenizer.json` + engine 52 lớp, kiểm tra [check_generation](../../tests/host.cpp) và chạy sinh text tiếng Việt thực tế ("Thủ đô của Việt Nam là" → "Hà Nội...", 25,08 tok/s).

## P3b-05

**Chất lượng và mốc hiệu năng**

Phụ thuộc: P3b-04

- [x] Kiểm NLL, tie và top-k của công cụ score bằng fixture tổng hợp.
- [x] Chốt ngưỡng trước holdout. Chấm fixture thật, PPL, cosine, top-1/5 và vị trí lệch. Đánh giá code, tiếng Việt, tool call.
- [x] So cùng ID với đối chứng theo kế hoạch. Lưu TTFT, prefill, decode, peak VRAM, token/J nếu có và p50/p95.

Bằng chứng: 26/12/2026 · MI50 32 GiB · [p3b-generation-mi50.json](../results/p3b-generation-mi50.json) đo tiếng Việt, tiếng Anh và Python code (64 token) cùng trên MI50: `grouped` đạt **24,44–25,08 tok/s decode** (sau tối ưu P3c đạt **29,33–29,88 tok/s**, `p50=33,50–34,00 ms`, `p95=33,88–34,87 ms`), prefill M=128 đạt **380,91 tok/s**, VRAM 14.122/32.752 MiB; `bf16_lut` đạt 14,23–14,31 tok/s decode. Chấm fixture thật `vi`/`code`/`tool`: top-1 1,0/1,0/0,956, cosine >0,995. Theo chỉ đạo của người dùng ngày 26/12/2026 giữ nguyên bản Meta QAT chính thức làm chuẩn duy nhất và bỏ qua đối chứng Unsloth Q4_K.

## P3b-06

**Tích hợp encoder Vision của Meta vào prefill HIP (T3)**

Phụ thuộc: P3b-04

- [x] Nhận ảnh PNG/JPEG trong Chat Completions và Responses và chuyển RGB vào muse-run.
- [x] Kiểm tra lịch sử nhiều lượt, giới hạn đầu vào và từ chối URL mạng.
- [x] Kiểm SHA-256 shard 4 và so ngược 1.309 tensor, chạy encoder 50 lớp và chèn embedding qua biên chunk.
- [x] Kiểm tra ISA và chạy cả hai API với encoder Meta trên MI50.

Bằng chứng: `tests/session_coordinator.cpp`, `tests.test_server.ServerIntegrationTests.test_vision_gateway` và [hướng dẫn chạy](../VISION.md).

## P3b-07

**Tăng tốc encoder Vision bằng W4A8 và W8A8 (T2)**

Phụ thuộc: P3b-06

- [x] Thêm đường GEMM nhóm 32 dùng dot4 trên gfx906, giữ trọng số gốc và đặt sau cờ thử nghiệm.
- [x] So sánh ABBA với FP32 trên hai ảnh, kiểm tra OCR, embedding và ISA.

Bằng chứng: [Kết quả Vision A8](../VISION.md#đo-trên-mi50-với-hai-ảnh-png), `tools/bench_vision.py` và `tests.test_server.ServerUnitTests.test_vision_a8_opt_in`.

## P3b-08

**Độ phân giải động cho Vision trên MI50 (T3)**

Phụ thuộc: P3b-07

- [x] Tính lưới theo tỷ lệ và ngân sách từng ảnh, mặc định 1.024 token. Kiểm tra JSONL nhiều ảnh và tương thích đầu vào cũ.
- [x] Nội suy vị trí, xử lý biên tile A8, chạy window attention và giới hạn vùng nhớ global attention.
- [x] Đo ABBA, kiểm tra ISA và so sánh OCR trên hai ảnh PNG qua gateway native.

Bằng chứng: [Đo độ phân giải động](../VISION.md#độ-phân-giải-động-trên-mi50), `tests/test_vision.py`, `tests/session_coordinator.cpp`.
