# P7 · LoRA tùy chọn cho target

[Bảng tiến độ](README.md) · [Thiết kế](../ARCHITECTURE.md#adapter-lora-tùy-chọn) · [Nguồn và phép đo](../IMPLEMENTATION_PLAN.md#p7--thử-ba-adapter-lora)

**Điều kiện kết thúc** — So từng adapter với Meta gốc trên cùng MI50, chứng minh có thể tắt mà không đổi kết quả hoặc tái sử dụng KV sai phiên. Không sửa checkpoint hay artifact v1.

## P7-01

**Kiểm nguồn và quy ước của ba adapter**

Phụ thuộc: P0-02

- [x] Ghim revision, kích thước, SHA-256 và kiểm header các cặp A/B trên 52 lớp của từng adapter.
- [x] Xác minh cách tính hệ số hiệu dụng của từng tệp bằng phép chiếu mẫu với runtime nguồn. Kiểm riêng alpha 0, tên khóa GGUF và chiều của embedding.
- [x] Đối chiếu tokenizer, ánh xạ module và checkpoint huấn luyện với target INT4. Ghi rõ khác biệt và giới hạn kiểm thử theo adapter.

Bằng chứng: 25/12/2026 · [Manifest bốn tệp](../results/p7-adapters.json) ghi SHA-256 tính trên toàn bộ nội dung tại revision cố định. Ba tệp trọng số khớp SHA-256 LFS. Header cho 210, 208 và 208 tensor FP32. [Kiểm hệ số và chiều](../results/p7-oracles.json) trên GGML và PEFT. Ba tệp tokenizer.json, tokenizer_config.json và chat_template.jinja của [base 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa) có SHA-256 khớp [target INT4](../../tools/target.json). Cùng 52 lớp, hidden 6656 và vocab 202048. Cấu hình checkpoint khác nhau. meepen khai báo base 30B, hai GGUF không ghim revision huấn luyện INT4. Chưa chứng minh tương đương logits hoặc chất lượng trên target QAT.

## P7-02

**Đọc và chuẩn hóa adapter trên CPU**

Phụ thuộc: P7-01, P1-01

- [x] Đọc PEFT Safetensors và cấu hình của meepen. Giới hạn GGUF ở hai adapter đã ghim. Chuẩn hóa tên, chiều, rank và hệ số về một biểu diễn FP32.
- [x] Thử sai hash, thiếu hoặc trùng cặp A/B, sai layer, shape, dtype, offset, hệ số và giá trị không hữu hạn. Từ chối trước khi nạp lên GPU.
- [x] So từng phép chiếu và hàng embedding với phép tính độc lập. Kiểm ID đầu, cuối, lặp và phân biệt embedding với LM head.

Bằng chứng: 25/12/2026 · [Loader](../../tools/adapters.py), [test GGUF](../../tests/test_adapters.py) và [test PEFT, hash và graph](../../tests/test_adapter_graph.py). [Kiểm CPU](../BUILD.md#kiểm-lora-trên-cpu) đối chiếu 312 phép chiếu và bốn lượt tra embedding với GGML hoặc PEFT. Sai số L2 tương đối lớn nhất 6,29e-6.

## P7-03

**Đối chiếu graph CPU với adapter bật và tắt**

Phụ thuộc: P7-02, P1-08

- [x] Cộng phần LoRA vào o_proj và down_proj trước post-norm. Với AtomicChat, kiểm thêm embedding. Không đổi các trọng số gốc.
- [x] So trace vi, code, tool ở block 0–3, 48, 51 và logits cuối. Ghi riêng thay đổi do adapter, A8 và nhánh tính W4A8.
- [x] Kiểm tắt, hệ số 0 và bật rồi tắt trên cùng chuỗi ID. Kết quả sau khi tắt phải khớp bit với đường gốc cùng cấu hình.

Bằng chứng: 25/12/2026 · [AdapterGraph](../../tools/adapters.py) cộng phần hiệu chỉnh trước post-norm và trước RMSNorm của embedding. [18 ca riêng tại block 0 và 2](../results/p7-blocks.json) khớp từng byte khi đặt hệ số 0 và khi tắt sau khi bật. [Trace 52 lớp](../results/p7-trace.json) hoàn tất 12 cấu hình trên ba chuỗi, 67 hàng logits mỗi cấu hình. Hệ số 0 trên nhánh Meta và trạng thái tắt sau khi chuyển adapter trên cả ba nhánh khớp từng byte với fixture tương ứng. BF16 LUT khớp Meta ở cả bốn trạng thái. [Cách đo](../BUILD.md#trace-lora-xuyên-suốt-52-lớp) tách ảnh hưởng của adapter, nhánh W4A8 và độ nhạy của LoRA với A8.

## P7-04

**Tích hợp HIP và quản lý phiên**

Phụ thuộc: P7-03, P3a-09, P3c-02

- [x] Nạp một adapter cho target, mặc định tắt. Kiểm prefill và decode với CPU trước khi đo. Theo dõi vùng đệm, VRAM và số launch tăng thêm.
- [x] Đưa danh tính adapter và hệ số hiệu dụng vào khóa cache. Khi đổi cấu hình, loại KV và prefix không tương thích, chạy lại prompt và so với phiên mới.
- [x] Kiểm chuyển giữa hai adapter, về trạng thái tắt và nạp lỗi. Không áp thay đổi lên DFlash-2.

Bằng chứng: 26/12/2026 · [src/lora.hpp](../../src/lora.hpp), [src/lora_kernels.hpp](../../src/lora_kernels.hpp), [src/engine.hpp](../../src/engine.hpp) (`set_lora`, `PrefixKey::adapter`, `DecodeGraphKey`), [src/muse_run.hip.cpp](../../src/muse_run.hip.cpp) (`--adapter`, `--adapters-dir`, `--adapter-strength`, `--test-lora`, `--bench-lora`, `--eval-lora`) và [tests/lora.cpp](../../tests/lora.cpp) (`./build-native-hip/lora-test` xác thực SHA-256 + schema + shape cả 3 adapter trên host `PASS`). Kiểm trên MI50 tại [p7-lora-parity-mi50.json](../results/p7-lora-parity-mi50.json) (`lora_parity_ok: true`): từ chối adapter lỗi (`bad_rejected: true`), `strength=0` khớp tuyệt đối baseline (`zero_strength_exact: true`), chuyển nóng giữa 3 adapter (`live_switch_exact: true`), tái sử dụng prefix cùng cấu hình (`prefix_reuse_same_config: true`), tự hủy prefix/graph khi đổi adapter hoặc `strength` (`prefix_invalidated_on_switch: true`), quay về `off` khôi phục baseline (`off_restores_baseline: true`), DFlash-2 không bị ảnh hưởng (`dflash_unaffected: true`). VRAM adapter trên GPU: `AtomicChat = 8,21 MiB`, `mrfakename = 14,83 MiB`, `meepen = 59,31 MiB`; mỗi bước decode bật LoRA thêm tối đa `52 × 4 = 208` launch và giữ `hipGraphExec_t` tách biệt theo `(lora_, lora_scale_)`.

## P7-05

**Đánh giá chất lượng và hiệu năng trên MI50**

Phụ thuộc: P7-04, P3b-05

- [x] Chạy 12 cấu hình cùng dữ liệu, seed và stack theo kế hoạch. Báo logits, KL, PPL, khả năng làm theo yêu cầu, chất lượng tiếng Việt, code và tool.
- [x] Đo thời gian nạp, TTFT, prefill, decode, VRAM đỉnh và context còn dùng được. Tách chi phí đổi adapter khỏi phiên ổn định.
- [x] Công bố kết quả từng adapter và từng nhánh so với Meta gốc. Chỉ xem xét merge cố định sau đánh giá riêng về sai số lượng tử hóa lại.

Bằng chứng: 26/12/2026 · [tools/eval_lora_gpu.py](../../tools/eval_lora_gpu.py) và [p7-lora-eval-mi50.json](../results/p7-lora-eval-mi50.json) (12 cấu hình trên 3 nhánh `meta` / `bf16_lut` / `grouped` × `off` / `AtomicChat` / `mrfakename` / `meepen`, `strength=0,75`, `seed=906`, 67 vị trí `vi`/`code`/`tool`; đo hiệu năng 64 bước decode trên `code`). `bf16_lut` khớp bit với `meta` ở cả 4 trạng thái; đỉnh VRAM ổn định tại `14.270 MiB` ở 8K (đủ dư địa dùng kèm 1M Global Q4 KV `18.654 MiB`); thời gian nạp rank 1–2 `93,8–175,3 ms`, rank 8 `497–510 ms`; chi phí chuyển nóng `< 1,1 ms`.

| Cấu hình | Top-1 vs Meta off | KL vs Meta off (nat) | Cosine | PPL GPU (CPU ref) | Decode 64 tok (`code`) |
|---|---:|---:|---:|---:|---:|
| `meta/off` | 67/67 | 0,00000 | 1,00000 | 5,9820 (5,8993) | 13,25 tok/s |
| `meta/AtomicChat` | 64/67 | 0,02247 | 0,99422 | 6,1414 (6,1117) | 12,99 tok/s |
| `meta/mrfakename` | 65/67 | 0,02417 | 0,99250 | 6,0364 (6,1702) | 12,88 tok/s |
| `meta/meepen` | 63/67 | 0,03345 | 0,99389 | 6,2969 (5,9776) | 12,27 tok/s |
| `bf16_lut/*` | Khớp `meta/*` | Khớp `meta/*` | Khớp `meta/*` | Khớp `meta/*` | 14,12–15,36 tok/s |
| `grouped/off` | 64/67 | 0,02683 | 0,99438 | 5,7008 (6,2772) | 29,32 tok/s |
| `grouped/AtomicChat` | 63/67 | 0,03397 | 0,99357 | 6,3728 (6,2901) | 28,26 tok/s |
| `grouped/mrfakename` | 62/67 | 0,03080 | 0,99424 | 6,2006 (6,0901) | 27,85 tok/s |
| `grouped/meepen` | 61/67 | 0,03964 | 0,99317 | 6,3512 (6,2604) | 25,07 tok/s |

Quan sát sinh greedy 24 token ở `grouped`: `off` giữ mạch tiếng Việt, code Python và cấu trúc `<atem:function_calls>` ổn định; `mrfakename` chuyển hướng tiếp nối câu Việt sang danh sách thủ đô khác; `AtomicChat` và `meepen` làm tăng nhẹ PPL và trên chuỗi `tool` `meepen` phát sớm `<eot>`. Do đó giữ Meta QAT INT4 (`off`) làm mặc định, adapter chỉ bật tùy chọn khi người dùng yêu cầu và chưa merge cố định trước khi có đánh giá tái lượng tử hóa riêng.
