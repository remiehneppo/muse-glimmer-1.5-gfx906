# Kiến trúc MI50 Native W4A8

## Phần đã có trong repo

| Mã nguồn | Phạm vi đã triển khai |
|---|---|
| [quant.py](../tools/quant.py) | `interleave` đổi thứ tự nibble. `activation` trả mã INT8 và scale FP16 theo token. `project` tính tổng nhóm nội bộ, trả ma trận FP32 [M,N]. Hàm group_sums trả tổng INT32 và deinterleave đảo layout |
| [checkpoint.py](../tools/checkpoint.py) | Xác minh manifest ghim, đọc theo hàng. Đã kiểm SHA256 ba shard và biên từng tensor |
| [convert.py](../tools/convert.py) và [container.py](../tools/container.py) | Ghi streaming và kiểm toàn bộ file .mi50 trên CPU |
| [decode.py](../tools/decode.py) | Giải mã FP32, FP64 và cast BF16 theo RTNE |
| [rows.py](../tools/rows.py) | Gộp và đảo Q/K/V/gate, FFN hai vùng hoặc xen cặp trên CPU |
| [check_meta.py](../tools/check_meta.py) | Đọc header ba shard và mẫu 64 hàng gate lớp 0 qua HTTP Range. Đảo layout mẫu và đối chiếu phép chiếu với FP64 dùng chung A8 |
| [plan.hpp](../src/plan.hpp) và [attention.hpp](../src/attention.hpp) | Kiểm giới hạn context, tính số slot, khoảng chỉ số ring và phân đoạn global. Chưa cấp phát KV hoặc tính softmax |
| [generation.hpp](../src/generation.hpp) | `extends` so tiền tố ID. `generate` gọi callback để lấy token, dừng ở 200001, 200008 hoặc giới hạn sinh. [Test host](../tests/host.cpp) dùng callback giả |
| [device.hpp](../src/device.hpp) và [probe.hip.cpp](../src/probe.hip.cpp) | Xác minh MI50 (`gfx906`, chấp nhận PCI `0x66a0`), kiểm phép cộng, dot4, dot2 và đo launch, copy, đọc HBM trên MI50 |
| [reference.py](../tools/reference.py) và [reference.cpp](../src/reference.cpp) | Trace CPU 52 lớp (`grouped`), tùy chọn tăng tốc projection bằng OpenMP |
| [kv.py](../tools/kv.py) và [trace.py](../tools/trace.py) | Q4 KV nhóm 32 và so từng điểm giữa hai fixture |
| [norm.hip.cpp](../src/norm.hip.cpp) và [bench_norm.py](../tools/bench_norm.py) | RMSNorm, A8 và tổng nhóm, chạy tách hoặc gộp trên MI50 |
| [unpack.hpp](../src/unpack.hpp) và [unpack.hip.cpp](../src/unpack.hip.cpp) | Hàm tách mã dùng chung với `grouped`. Đã đo 32/64/128 bit trên MI50 |
| [gemv.hpp](../src/gemv.hpp) | Kernel `grouped` (`tiled_gemv`, `gemv`) trên MI50 |
| [gemm.hpp](../src/gemm.hpp), [gemm.hip.cpp](../src/gemm.hip.cpp) và [dispatch_gemm.hpp](../src/dispatch_gemm.hpp) | Kernel small-M (`gemm_splitg_smallm` 1-bar/2-bar `M=4,8,16`, `interleaved_gemv` `M=1..4`) và GEMM prefill `grouped` (`8x16`/`8x64`/`16x16`/`16x32`/`16x64`/`32x64`/`64x64` XOR-swizzle `kFastSwiz64`, 0 spill) + bảng chọn kernel |
| [container.hpp](../src/container.hpp) và [workspace.hpp](../src/workspace.hpp) | Reader container `.mi50` v1 (kiểm SHA-256, layout) và cấp phát tĩnh VRAM weights/KV/scratch |
| [attention_kernels.hpp](../src/attention_kernels.hpp), [wave_attention.hpp](../src/wave_attention.hpp), [prefill_attention.hpp](../src/prefill_attention.hpp) và [attention.hip.cpp](../src/attention.hip.cpp) | QK norm, half-split RoPE FP64, SWA ring FP16, `wave_attention` / `wave_attention_verify`, `prefill_attention_fa2_s` (`TileQ=4, TileK=32/64`, FA2 prefill) và split-K global trên MI50 |
| [kv_q4_kernels.hpp](../src/kv_q4_kernels.hpp) và [kv_q4.hip.cpp](../src/kv_q4.hip.cpp) | KV global Q4 nhóm 32 (`KvQ4Group` 20 B), kernel ghi/đọc tile dùng chung 1/2/4/8 head và benchmark đến 1M token trên MI50 |
| [lm_head_kernels.hpp](../src/lm_head_kernels.hpp) và [lm_head.hip.cpp](../src/lm_head.hip.cpp) | Embedding norm, softcap, LM head argmax gộp 8-lane & `VerifyArgmaxStore` trên MI50 (4 byte D2H) |
| [engine_kernels.hpp](../src/engine_kernels.hpp), [engine.hpp](../src/engine.hpp) và [muse_run.hip.cpp](../src/muse_run.hip.cpp) | Engine 52 lớp trên MI50: fusion `post_norm_res_pre_norm_a8`, SwiGLU 78-block, decode giữ trạng thái GPU, HIP Graphs, `--serve` và DFlash-2 tích hợp |
| [kv_transfer.hpp](../src/kv_transfer.hpp), [session_cache.hpp](../src/session_cache.hpp) và [server.py](../tools/server.py) | Chuyển block KV, Radix LRU cache nhiều phiên trên host RAM (kèm snapshot ring assistant `40 MiB`) và FastAPI OpenAI-compatible gateway |
| [verify_gpu_trace.py](../tools/verify_gpu_trace.py) và [chat.py](../tools/chat.py) | Đối chiếu trace 52 lớp GPU với chuẩn CPU và CLI sinh văn bản một lượt / `--interactive` |
| [fetch_assistant.py](../tools/fetch_assistant.py), [convert_assistant.py](../tools/convert_assistant.py) và [dflash_ref.py](../tools/dflash_ref.py) | Tải, đóng gói 107 section `.local/glimmer-assistant.mi50` (36 W4 + 45 BF16) và chuẩn BF16 NumPy DFlash-2 |
| [w4a16_kernels.hpp](../src/w4a16_kernels.hpp), [dflash_kernels.hpp](../src/dflash_kernels.hpp) và [dflash.hpp](../src/dflash.hpp) | Drafter DFlash-2 v2: W4A16 repacked `w4a16_splitg_fdot2`, gộp `qkv`, GQA-4 `fdot2` split-K, HIP Graph `graphs_[3][3]`, `AdaptiveDraftPolicy`, top-16 CandidateSelector, tap capture và rollback ring trên MI50 |
| [lora.hpp](../src/lora.hpp), [lora_kernels.hpp](../src/lora_kernels.hpp), [lora.cpp](../tests/lora.cpp) và [eval_lora_gpu.py](../tools/eval_lora_gpu.py) | Loader GGUF/PEFT ghim SHA-256, kernel HIP FP32 Split-K v2 Wave64 (`lora_a_proj_splitk_kernel` / `lora_b_add_splitk_kernel`) cho `embed_tokens`/`o_proj`/`down_proj`, tích hợp `PrefixKey`/`DecodeGraphKey` và đánh giá `grouped` + Q4 KV trên MI50 |
| [score.py](../tools/score.py) | So hai bộ logits đã có cùng chuỗi ID. [Test](../tests/test_score.py) dùng fixture tổng hợp |

Các mục dưới đây mô tả hợp đồng của model và thiết kế đích. Xem [checklist](tickets/README.md) để phân biệt phần đã kiểm trên host, phần đã cross-compile và phần cần chạy trên GPU.

## Nguồn và phạm vi

Hai checkpoint QAT của Meta là nguồn trọng số nền. P7 thử LoRA rời cho target. Converter chỉ đổi cách lưu, không tìm lại lưới, scale hay offset. Lượng tử activation và KV trong lúc suy luận theo recipe của target là thao tác riêng.

Target [meta-models/Muse-Glimmer-1.5-30B-INT4 tại a40eef9](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf). Shard 1–3 chứa phần text. Bỏ shard 4 chứa vision. [Cấu hình](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/a40eef960bfbb0afd41ced4ba1fc168f46d968bf/config.json), [layout](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/a40eef960bfbb0afd41ced4ba1fc168f46d968bf/packed_quant_config.json) và [recipe QAT](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/a40eef960bfbb0afd41ced4ba1fc168f46d968bf/qat_quantization_spec.json) là chuẩn đối chiếu. Dùng tokenizer và template cùng revision.

Target có 52 block, hidden 6656, FFN 19968, vocab 202048. Có 418 ma trận × 3 tensor (packed, scale, offset) và 209 vector norm, tổng cộng 1463 tensor trước gộp. Payload text nguồn là 14.364.686.336 byte, xấp xỉ 13,38 GiB, chưa tính header, padding, KV hay scratch.

| Ma trận | Số lượng | Shape [N, K] trước khi pack |
|---|---:|---|
| Embedding và lm_head độc lập | 2 | [202048, 6656] |
| Q và gate attention | 104 | [4096, 6656] |
| K và V | 104 | [256, 6656] |
| O | 52 | [6656, 4096] |
| Gate và up FFN | 104 | [19968, 6656] |
| Down FFN | 52 | [6656, 19968] |

## Hợp đồng số học

- **W4.** Mỗi hàng chia nhóm 256 theo K. Cột chẵn nằm ở nibble thấp. Mã 0–15, scale và offset phân số FP16. Giải mã bằng `(q + offset) * scale` trong FP32. Chuẩn dequant Meta có bước cast BF16. Giữ nguyên bit của cả ba tensor khi repack.
- **A8.** Mỗi token có một `sx = fp16(max(amax / 127, 2^-24))` trên toàn K. Làm tròn `x / sx` đến số nguyên gần nhất, hòa chọn số chẵn, chặn trong [-127,127]. Tính tổng mã INT32 riêng từng nhóm 256. Kernel GEMV grouped dùng lại tổng giữa các hàng trọng số. Bộ đo RMSNorm dùng 256 luồng cho một vector, cộng bình phương FP32 theo cây trong LDS. Mỗi wave 64 luồng tính tổng mã của từng nhóm 256. Đường gộp tính amax cục bộ khi ghi norm, vẫn giữ đầu ra FP32 để kiểm từng phần tử. Chỉ áp centered một lần khi đọc trọng số BF16 gốc đã mở rộng sang FP32.
- **Projection.** [Chuẩn CPU](../tools/quant.py) tính `sx * Σg scale[g] * (dot_i32[g] + offset[g] * sum_i32[g])` với tích lũy ngoài nhóm FP32. Theo [ADR-0001](adr/ADR-0001-grouped-only-architecture.md), toàn bộ runtime MI50 chỉ giữ nhánh **`grouped`** (`v_dot4_i32_i8`). Embedding chỉ giải mã hàng được chọn.

## Layout và kernel dự kiến

Converter ngoại tuyến tạo `glimmer-target.mi50`. Mỗi 256 weight dùng 128 byte mã và 4 byte metadata. Layout tham chiếu tách mảng mã và mảng cặp FP16 (scale, offset). Trong mỗi từ 32 bit, byte i chứa `q[i] | (q[i+4] << 4)` với i từ 0 đến 3. Hai phép tách nibble tạo hai toán hạng cho dot4. Layout 1 nối Q, K, V, gate theo thứ tự này. FFN xen gate hàng i rồi up hàng i, áp dụng cho cả mã và metadata. Embedding và lm_head có vùng riêng.

Định dạng thử nghiệm v1 dùng header 168 byte little-endian, revision 40 byte ASCII và 629 mục gồm 210 vùng mã, 210 vùng metadata và 209 norm BF16. Mỗi mục lưu tên UTF-8, dtype, shape, offset tuyệt đối và độ dài tính theo byte. SHA256 bảo vệ riêng phần đầu, bảng mục và từng vùng. Vùng dữ liệu bắt đầu tại bội số 4096, mỗi tensor tại bội số 256, padding bằng 0. Xem [mô tả trường](../tools/container.py) và [lệnh kiểm](BUILD.md#converter-cpu).

Định dạng trên đĩa phải có version, revision nguồn, checksum, shape, dtype, offset và chiều dài từng vùng. Ghi little-endian với offset tường minh, không ghi trực tiếp struct C++. Thử căn vùng dữ liệu 4096 byte và tensor 256 byte. Chốt layout sau benchmark, cho phép loader từ chối version không tương thích.

[MI50](https://rocm.docs.amd.com/en/docs-7.2.3/reference/gpu-arch-specs.html) có 60 CU, Wave64 và 64 KiB LDS/CU. Dùng C++20/HIP, tích vô hướng bằng `v_dot4_i32_i8`. Một wave thực hiện reduction trong các nhóm lane. Khi nhiều wave cùng tính một kết quả, dùng LDS và barrier trong workgroup hoặc tách kernel để gộp giữa các workgroup.

### Layout và chuyên biệt hóa theo shape

M là số hàng activation. N và K là số hàng và số cột của weight trước khi pack. Dùng template C++ cho các kích thước phổ biến. Với tile cuối thiếu hàng, phải giới hạn cả chỉ số đọc và ghi trong vùng hợp lệ.

| Phép chiếu | N × K | Thứ tự hàng cần kiểm |
|---|---|---|
| QKVG | 8704 × 6656 | Q, K, V, gate |
| O | 6656 × 4096 | Thứ tự head sau attention |
| Gate/up | 39936 × 6656 | Hai vùng riêng hoặc từng cặp cùng chỉ số |
| Down | 6656 × 19968 | Đầu vào sau SwiGLU |
| LM head | 202048 × 6656 | Thứ tự token ID |

[Gate/up theo cặp](BUILD.md#gate-và-up-theo-cặp) dùng hàng 2i cho gate và 2i+1 cho up trong v1. Mỗi nhóm 32 lane tính một cặp, mỗi lane đọc tám mã A8 cho cả hai hàng và giữ hai tổng riêng. Một block 128 luồng xử lý tối đa bốn cặp. Đầu ra vẫn xen cặp FP32 trước SiLU. Bộ đo chạy độc lập với profile GEMV.

[SwiGLU trước down](BUILD.md#swiglu-và-a8-trước-down) ghi z FP32 theo thứ tự `(gate × sigmoid(gate)) × up`. Đường gộp tính luôn cực đại trị tuyệt đối cho mỗi nhóm 256 phần tử. Đường tách đọc lại z trong kernel riêng. Sau khi 78 nhóm hoàn thành trên cùng stream, mỗi workgroup của kernel A8 đọc đủ 78 cực đại để tính cùng một scale FP16 cho toàn token. Mỗi nhóm ghi 256 mã INT8 và một tổng INT32. Chỉ luồng đầu của nhóm đầu ghi scale chung.

[Down và post-norm](BUILD.md#down-và-post-norm) chiếu A8 từ 19.968 về 6.656 phần tử. Mỗi block HIP xử lý bốn hàng và có thể ghi luôn tổng bình phương của bốn đầu ra FP32 đã nhân sx. Sau khi kết thúc launch, một workgroup 256 luồng gộp đủ 1.664 tổng, chia cho 6.656 rồi cộng epsilon 1e-8 trước căn bậc hai. Post-norm dùng hệ số 1 + weight và cộng residual sau attention đúng một lần.

[Bộ đo FFN](BUILD.md#ffn-từ-residual-đến-residual) dùng chung kernel với các bộ đo thành phần. Các phép chiếu đọc scale A8 từ bộ nhớ thiết bị sau kernel lượng tử hóa trên cùng stream. Đầu vào down của mỗi nhánh lấy từ SwiGLU của chính nhánh đó. Báo cáo grouped có thêm phép đối chứng giữ nguyên A8 của Meta để tách ảnh hưởng của các bước trước down.

Thử layout riêng cho GEMV (M=1), small-M (2–16), GEMM prefill (M>16), embedding và LM head. Đây là phân vùng khởi đầu. Đo cả hai phía của mỗi ngưỡng. Embedding cần truy cập một hàng, LM head thường quét toàn vocab. Mỗi tensor có mã layout và quy tắc đảo hoán vị. Chỉ giữ thêm bản sao cho ma trận có lợi ích toàn bước sau khi tính chi phí nạp, VRAM, KV và scratch ở context mục tiêu.

### Nhánh `grouped` duy nhất cho MI50 ([ADR-0001](adr/ADR-0001-grouped-only-architecture.md))

Theo [ADR-0001](adr/ADR-0001-grouped-only-architecture.md), target W4A8 trên MI50 sử dụng duy nhất công thức **`grouped`** (`v_dot4_i32_i8` với bố trí `mi50-v1`), cùng `interleaved_gemv` cho các phép chiếu trong lớp khi `M=1..4` và `gemm_prefill` từ `M=5` với đầu vào A8 căn 16 byte. Với dữ liệu đã hoán vị nhưng A8 lệch căn, dùng `small_m_gemm` cho `M=1..4`. Các nhánh thử nghiệm `meta`, `bf16_lut`, `grouped_row`, `row_split_meta` và các bộ đo/test riêng của chúng đã được gỡ bỏ khỏi repo.

[Bộ nạp trọng số target](../src/weight_upload.hpp) nhận danh sách tensor và offset VRAM từ engine. Hai vùng RAM ghim 16 MiB luân phiên đọc tệp và truyền dữ liệu sang GPU. HIP event bảo vệ từng vùng cho đến khi DMA hoàn tất. Với `--verify-sha`, loader cập nhật SHA-256 theo từng khối và so sánh sau mỗi tensor. Loader luôn đọc lại tối đa 256 byte đầu và cuối vùng trọng số để đối chiếu trước khi đổi layout.

Sau khi xác minh upload, [engine](../src/engine.hpp) hoán vị từng nhóm 256 trọng số trong các ma trận QKVG, O, gate/up và down cùng LM head. Mỗi tile chứa 128 hàng. Tại nhóm `g`, các hàng liên tiếp nằm cạnh nhau. Mã INT4 và cặp scale/offset dùng cùng [hàm tính vị trí](../src/bench_input.hpp). File `.mi50` giữ nguyên. Embedding vẫn lưu theo hàng. LM head dùng chung cho target W4A8 và drafter W4A16, đệm 64 hàng bằng 0 trên VRAM trước khi hoán vị. Chỉ 202.048 hàng thật tham gia tính logits và chọn token. [Bộ chuyển đổi trên GPU](../src/dispatch_gemm.hpp) dùng tạm 16 MiB khi khởi tạo. Decode, small-M và prefill dùng chung một bản trọng số trên VRAM.

Khi decode, O projection dùng 16 lane cho mỗi hàng, tính hai nhóm 256 song song và cộng theo thứ tự gốc. Các phép chiếu khác dùng 8 lane mỗi hàng. Kernel A8 trước O dùng 16 wave cho 4.096 phần tử.

Với hàng A8 và bước hàng đều căn 16 byte, [bộ chọn kernel](../src/dispatch_gemm.hpp) ưu tiên `gemm_splitg_smallm` (đọc trọng số repacked, tùy chọn `OneBarrier` giảm bằng double-buffered LDS `red_lds[2][SplitG-1]`, bit-exact `memcmp == 0`) ở các mốc DFlash verify (`M=4` toàn bộ `1bar_pf`; `M=8` `o`/`gate_up` `2bar_pf` + `qkvg`/`down` `2bar_npf`; `M=16` `gate_up` `2bar_pf` + `qkvg`/`o`/`down` `1bar_pf`), `interleaved_gemv` cho `M=1..3`, tile 8×16/16×32 cho các shape small-M khác (`M=5..16`), tile 32×64 cho `M=19..32` và `gemm_prefill<64, 64>` XOR-swizzle (`kFastSwiz64`: `16 KiB` LDS, `84 VGPR`, `12w/CU`, `0` bank conflict, `P12-01`) từ `M=33` trở lên. Với 17–18 hàng, dùng tile 16×32 và xử lý 1–2 hàng dư bằng GEMV. GEMV dùng chung trọng số cho tối đa 4 hàng, với bộ tích lũy FP32 riêng cho từng hàng. N luôn chia hết cho 128 ở bốn phép chiếu đã hoán vị. Nếu sau các tile 64×64 đầy đủ còn 1–32 hàng, chạy riêng phần dư bằng GEMV hoặc tile nhỏ theo số hàng còn lại. Với 33–63 hàng dư, chạy chung một lần. Luồng thừa đọc A8 và tổng nhóm ở hàng hợp lệ cuối cùng, bỏ qua đọc scale đầu vào và ghi kết quả. Tile 64×64 đầy đủ vẫn bỏ qua kiểm tra biên hàng. Xem [kết quả đo tại các ngưỡng](results/mi50-round5.json) và [P10-06](results/p10-06-verify-gemm16-fa2v-mi50.json).

Ở tile 64×64, trục X của grid chạy theo hàng token để các workgroup liền nhau có thể tái sử dụng trọng số. Lần đồng bộ sau bước con thứ ba đã bảo vệ buffer đầu tiên. Kernel có thể bắt đầu nạp nhóm mới ngay sau bước thứ tư. [Đo A/B cho phần dư](results/mi50-round7-tails.jsonl) bao gồm cả trường hợp chỉ có một tile.

## Graph target

[Trace CPU](BUILD.md#trace-cpu-52-lớp) chạy `grouped` trực tiếp qua `project(interleave(packed), ...)` hoặc `libmuse-reference.so` với `OMP`, dùng chung activation A8, residual FP32, KV local BF16/FP16 và KV global Q4 nhóm 32.

Bốn norm có trọng số trong mỗi block dùng hệ số 1 + weight. Final norm dùng weight trực tiếp. Embedding và QK norm không có trọng số.

1. Tra embedding, chuẩn hóa rồi vào 52 block. Xử lý hệ số RMSNorm centered đúng một lần. Epsilon thường 1e-5, post-norm 1e-8.
2. Sau input norm, lượng tử A8 chung cho Q/K/V/gate. GQA 32 Q và 2 KV head, mỗi head 128 chiều. Chuẩn hóa Q/K theo head, áp hệ số Q 3,87 đúng một lần. Giữ thứ tự half-split của Meta.
3. Block đánh số từ 0. Block có `i % 4 == 3` dùng global NoPE. 39 block còn lại dùng RoPE theta 500000 và cửa sổ 2048. Nhân kết quả attention với sigmoid(gate) trước A8 và O. Post-norm rồi cộng residual.
4. Pre-FFN norm → A8 → gate/up → SwiGLU → A8 → down → post-norm → residual. Sau block cuối, final norm → A8 → lm_head, áp output multiplier 0,19611613513818404 và softcap 20. Kiểm tra từng điểm với graph tham chiếu trước khi fuse.

### LM head và sampling

Prefill thông thường chỉ chiếu vị trí cuối. Khi cần trace, chấm PPL hoặc verify, trả đủ các vị trí cần thiết. Trên đường verify DFlash-2, `VerifyArgmaxStore` trong `muse_run`/`engine.hpp` ghi thẳng ID argmax từng slot và bỏ qua ghi `12,9 MiB` logits ra VRAM (`P10-01`). Greedy gộp projection với argmax cục bộ rồi chọn toàn cục sau multiplier và softcap, hòa chọn ID nhỏ hơn. Sampling chạy top-k và lấy mẫu trên GPU theo cấu hình đã hỗ trợ, dùng đường logits đầy đủ nếu phép lọc cần cả phân phối. Giữ trạng thái RNG và token trên GPU, chỉ trả ID khi sinh thường. So với logits đầy đủ trên cùng dữ liệu và seed.

### Lịch chạy

Khởi đầu bằng một HIP stream, cấp phát workspace trước decode, không cấp phát hay đồng bộ host theo layer. Truyền vị trí, độ dài và trạng thái sampler qua buffer thiết bị. Đo khoảng trống giữa launch trước khi thử HIP Graphs với shape cố định. Khi shape, địa chỉ hoặc cấu hình thay đổi, dùng đường chạy thường hoặc capture lại. Chỉ thử persistent kernel nếu vẫn còn chi phí điều phối đáng kể sau các bước trên.

Khi decode dùng bộ lấy mẫu GPU, `decode_step_epilogue` ghi token kế tiếp vào cả buffer thiết bị và một ô `hipHostMallocMapped` có địa chỉ cố định trong vòng đời engine. Host đọc ô sau `hipStreamSynchronize` rồi mới quyết định tiếp tục. Bước này giữ thứ tự cập nhật prefix, RNG và kiểm tra dừng của callback. Xem [phản biện P8](P8_REVIEW.md) về rủi ro chạy trước hai bước.

## Thiết kế KV và ngữ cảnh

Chuẩn QAT Meta dùng BF16 cho 39 lớp SWA (cửa sổ 2048 token) và Q4 nhóm 32 cho 13 lớp global (K sau QK norm và V sau projection, `20 B / 32` phần tử). Theo [ADR-0001](adr/ADR-0001-grouped-only-architecture.md), `MuseEngine` và `muse-run` **mặc định bật Global Q4 KV (`--kv-mode q4`)** kết hợp SWA FP16 (`swa-fp16-global-q4`), vẫn giữ `--kv-mode fp16` làm tùy chọn kiểm chứng.

[Plan](../src/plan.hpp) cấp SWA `min(capacity, 2048 + chunk)` slot mỗi lớp để ghi trước chunk mà vẫn giữ lịch sử. [Key ranges](../src/attention.hpp) tách tối đa hai vùng khi vòng đệm quay đầu. Global giữ toàn bộ prefix. Tại 1.048.576 token, 13 lớp global chỉ tốn 4,0625 GiB với Q4 (tổng VRAM với workspace `~18,65 GiB`, so với `27,81 GiB` của FP16) nên chạy trọn context 1M trên MI50 32 GiB ([p4-vram-matrix-mi50.json](results/p4-vram-matrix-mi50.json)).

Khi nạp nhiều token, [prefill attention](../src/prefill_attention.hpp) dùng chung một tile tám cặp K/V cho 16 query head thuộc cùng KV head. Khi bật `--adaptive-split-k`, đường prefill (`m >= 16`) chạy FlashAttention-2 `prefill_attention_fa2_s` (`TileQ=4`, `Block=512`, `16w/CU`, `62–63 VGPR`, zero spill, `TileK=64` cho `m >= 128` và `TileK=32` cho `16 <= m < 128`, `v_exp_f32` + zero-LDS DPP `dpp_sum_8`, `P9-03`). Khi xác minh draft từ DFlash-2 hoặc lookup, target dùng lịch split riêng của từng vị trí như decode M=1. Đường adaptive nhiều split dùng `wave_attention_verify`, các block nhiều token còn lại dùng `ordered_attention`. Đường FA2 verify trước đây làm lệch token greedy trong [probe 256K](results/mi50-p14.md). Trên lịch cố định, mỗi block xử lý một phần KV cho hai token khi `m >= 512` hoặc khi Global Q4 có `m >= 128` và ít nhất 16 split; các trường hợp còn lại xử lý một token. Khoảng khóa chung tính theo vị trí tuyệt đối, mỗi wave lọc cả hai biên của phần KV theo token trước khi tính softmax. Chỉ lúc đọc cache mới quy đổi sang vị trí vòng SWA. Các biến thể TileQ 4/8 và tích vô hướng `fdot2` có bù cho SWA chỉ có trong `muse-attn`. Kernel dùng 16 lane cho mỗi query head khi `m × splits < 96`, 8 lane ở các kích thước lớn hơn. Thứ tự cộng trong tích vô hướng và thứ tự đọc khóa giữ nguyên so với kernel cũ. Với điểm hữu hạn, một trong hai hệ số softmax luôn bằng 1. Kernel tính hệ số còn lại bằng `expf(-fabsf(score - peak))` và chỉ nhân lại tổng cùng vector tích lũy khi gặp cực đại mới. Nếu có nhiều phần, mỗi block [gộp split-K](../src/attention_kernels.hpp) có 128 luồng, mỗi luồng phụ trách một thành phần đầu ra.

Với đúng 4 split và LoRA tắt, decode gộp reduce, gate và A8 trong `attention_reduce_a8`. Một block 1.024 luồng xử lý 32 head theo thứ tự split cũ. Profiler tính cả A8 trong thời gian split-K ở đường này. LoRA cần đầu ra FP32 sau gate nên vẫn dùng hai kernel riêng. Prefill, trace và verify cũng giữ đường riêng.

Khi decode một token theo lịch cố định, [ordered_attention](../src/prefill_attention.hpp) dùng bốn wave với Global Q4 và tám wave với FP16 cho mỗi head và mỗi phân vùng tối đa 2.048 khóa. Với Q4, mỗi lane giải mã bốn thành phần V liền nhau trong một từ 32 bit. Khi prefill với TileQ 2, mỗi lane giải mã hai thành phần K và V liền nhau. Kernel tính song song điểm và cực đại tích lũy, rồi dùng hai wave cập nhật softmax và vector đầu ra theo thứ tự khóa cũ. [Đo đối đầu với llama.cpp](results/mi50-vs-llama.md) dùng chunk 512 cho cả hai lịch.

Khi bật `--adaptive-split-k` và chạy một token, [lịch split-K](../src/attention.hpp) chia độc lập cửa sổ SWA và chuỗi global. Tại vị trí 8.192, mỗi lớp SWA có 32 phần KV, mỗi lớp global có 64. Cặp số này và chế độ KV thuộc khóa HIP Graph. Với lịch adaptive, Global Q4 chuyển từ 128 lên 256 phần tại vị trí 131.072, Global FP16 vẫn chuyển tại 65.536. Hai kernel thử nghiệm [GQA theo tile](../src/gqa_tile_q4.hpp) dùng `fdot2` hoặc `sdot4` chỉ có trong `muse-kv-q4`. Từ vị trí 32, [kernel Wave64](../src/wave_attention.hpp) xử lý bốn khóa FP16 hoặc tám khóa Q4 song song trong mỗi wave, gộp softmax theo tile và trả partial cho cùng kernel reduce. Khi global Q4 có từ 64 phần, mỗi wave dùng chung K/V cho hai Q head kề nhau trong cùng nhóm GQA. Mỗi head vẫn có trạng thái softmax riêng. Thứ tự phép toán của lịch adaptive có thể làm lệch chuỗi token so với lịch mặc định. Với lịch mặc định hoặc prefill nhiều token, mỗi lớp SWA chạy một phần, lớp global chia theo đoạn 2.048 khóa. Khi xác minh một block DFlash, engine dùng lịch decode tương ứng với từng vị trí truy vấn, kể cả khi block vượt qua ngưỡng đổi lịch. Hai đường dùng chung vùng nhớ partial theo nhu cầu lớn hơn. Xem [đo kiểm decode MI50 và kế hoạch tối ưu](MI50_DECODE_PLAN.md).

Với SWA FP16 trên lịch adaptive, từ 16 split (vị trí 1.024) một wave xử lý hai Q head kề nhau của cùng KV head. Chúng dùng chung các lần tải K/V. Query vẫn là FP32, tile giữ hai khóa mỗi nhóm 16 lane và thứ tự giảm tổng giữ nguyên. Với 4 hoặc 8 split chỉ chạy một Q head mỗi wave. Số head được xác định từ lịch split hiện có trong khóa HIP Graph. [Đo P9-01](results/p9-01-mi50.md) so với các biến thể `fdot2` trong benchmark.

### GQA và prefix cache

- **Chia sẻ KV.** Cho 1, 2, 4 hoặc 8 Q head cùng KV head dùng chung tile trong workgroup. Với Q4, thử giải mã một lần rồi dùng lại. Kết hợp chia đoạn global và gộp softmax bằng max, tổng mũ và tổng vector có trọng số của từng đoạn. So với một head/workgroup theo context, kiểm mặt nạ, LDS, VGPR, số workgroup và thời gian.
- **Tái sử dụng trong phiên.** Lưu chuỗi ID đã thực sự ghi KV và vị trí tuyệt đối. Chỉ xử lý hậu tố nếu toàn bộ lịch sử đã ghi là tiền tố chính xác của prompt mới và model, tokenizer, chế độ KV còn khớp. Token vừa lấy mẫu nhưng chưa ghi KV vẫn thuộc hậu tố. Nếu hậu tố rỗng, dùng lại logits cuối hợp lệ hoặc tính lại. Nếu prompt ngắn hơn, phân nhánh, đổi cấu hình hoặc reset, xóa trạng thái và tính lại. Không lùi con trỏ qua dữ liệu SWA đã bị ghi đè. Hoãn snapshot và chia sẻ nhiều phiên.

[PrefixState](../src/prefix.hpp) đã được tích hợp vào [MuseEngine](../src/engine.hpp) cùng KV GPU, hỗ trợ tái sử dụng hậu tố trên SWA ring/global qua các lượt `--serve` và kiểm chứng trên MI50 ([p3c-prefix-reuse-mi50.json](results/p3c-prefix-reuse-mi50.json)). `prepare` trả số token có thể dùng lại; nếu trả 0, engine bắt đầu lại từ vị trí 0. Chỉ đọc logits đã lưu khi toàn bộ prompt trùng với lịch sử và logits còn hiệu lực. Mỗi lần `forward` ghi tối đa một chunk và cập nhật metadata sau khi callback ghi KV thành công.

## Adapter LoRA tùy chọn

[Thiết kế P7](tickets/P7-adapters.md) giữ nguyên mã INT4, scale, offset và checksum của artifact gốc. Nạp tối đa một adapter tại một thời điểm trên cả CPU ([adapters.py](../tools/adapters.py)) và MI50 ([lora.hpp](../src/lora.hpp), [lora_kernels.hpp](../src/lora_kernels.hpp)), mặc định tắt. Phạm vi đọc GGUF giới hạn ở hai adapter đã ghim SHA-256 (`AtomicChat` rank 1 có embedding delta và `mrfakename` rank 2), còn `meepen` đọc PEFT Safetensors + `adapter_config.json` (rank 8).

Với vector cột x, dùng `y = W4A8(x) + s × B(Ax)` trực tiếp trên activation FP32 trước khi lượng tử A8 (`d_attn_out` cho `o_proj`, `d_swiglu` cho `down_proj`), giữ nguyên nhánh W4A8 gốc. Trên GPU, [lora.hpp](../src/lora.hpp) pre-transpose ma trận `B` về `[rank, rows]` và [lora_kernels.hpp](../src/lora_kernels.hpp) chạy nhánh Split-K v2 Wave64 zero-LDS (`lora_a_proj_splitk_kernel` / `lora_b_add_splitk_kernel`, `P8-04`) giúp giảm overhead của `meepen` từ `+26,35%` xuống `+6,13%` (`41,57 tok/s`), đồng thời giữ nguyên độ chính xác FP32. Với `AtomicChat`, `embed_lookup_lora_norm` cộng phần delta embedding theo ID trước khi chạy RMSNorm không trọng số (`eps=1e-5`). [lora.hpp](../src/lora.hpp) tự tính lại hệ số `s` giống [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/d8c5a344f5c090eb2bbccdf43659911ca369a850/src/llama-adapter.h#L52-L57) (dùng `strength * alpha / rank` khi `alpha != 0`, hoặc `strength` khi `alpha == 0`).

Cả [PrefixState](../src/prefix.hpp) lẫn `DecodeGraphKey` trong [MuseEngine](../src/engine.hpp) đều gắn danh tính adapter (`AdapterKey{revision, sha256, "hip-fp32-v1", lora_scale_}` khi `lora_scale_ != 0`, ngược lại `nullopt`). Khi tắt hoặc `strength = 0`, nhánh LoRA bị bỏ qua hoàn toàn (0 launch phụ, khôi phục đúng đường gốc và prefix tương thích); khi đổi adapter hoặc `strength`, engine tự hủy KV/prefix cũ và tái dựng `hipGraphExec_t` tách biệt, đồng thời không truyền sang drafter DFlash-2 (`--assistant`). Kết quả parity và 12 cấu hình MI50 xem tại [p7-lora-parity-mi50.json](results/p7-lora-parity-mi50.json) và [p7-lora-eval-mi50.json](results/p7-lora-eval-mi50.json).

## Thiết kế drafter W4A16 tùy chọn

[meta-models/Muse-Glimmer-1.5-30B-INT4-assistant tại 1966a87](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/blob/1966a87abdb368b106ae19d1382667ecf6d0b928/packed_quant_config.json) có 36 ma trận W4, 45 tensor BF16, activation và KV BF16. Đóng gói riêng thành `.local/glimmer-assistant.mi50` (107 section), tái sử dụng trực tiếp `embed_tokens` và `lm_head` trên VRAM từ target (`muse-run` chỉ tốn thêm ~1,8 GiB cho trọng số assistant, 40 MiB BF16 SWA-2048 KV và ~15 MiB scratch). [Config DFlash-2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/blob/1966a87abdb368b106ae19d1382667ecf6d0b928/config.json) dùng block `{16, 8, 4}` (hoặc `--draft-block adaptive` với `AdaptiveDraftPolicy` EMA), tap sau các block `0, 12, 24, 36, 48` (tức đầu vào lớp `1, 13, 25, 37, 49`), dynamic 2-tap grouped conv (clamp ở đầu block), attention hai chiều trong block + SWA-2048 BF16, và `CandidateSelector` top-16. Sau `P10-02..P10-07`, drafter repack tại chỗ `weight_group<128>` (`w4a16_splitg_fdot2`, zero spill, `16w/CU`), bật `FastF16Dequant=true` (`0x64006400` magic FP16 dequant, trừ `1024.0` trước khi nhân `scale`) trên 5 lệnh gọi nóng non-trace (`enqueue_draft_fwd` / `enqueue_draft_head`, giữ đường trace và `commit_context` ở exact-BF16), gộp `qkv [6144, 6656]` (chỉ tính lát `k/v` khi commit), dùng GQA-4 `fdot2` split-K (`dflash_attn_gqa4_fdot2_kernel<1|8|16>`), top-K/selector song song (`dflash_topk_stage1_kernel` Wave64 shuffle-reduce + `dflash_topk_stage2_merge_kernel` + `dflash_selector_walk_kernel`), short-tail guard (`rem_out <= 2` chạy bước đơn có capture tap + `commit_context`; `rem_out <= 3` kẹp `<= 4`; `rem_out <= 7` kẹp `<= 8`), capture HIP Graph `graphs_[3][3]` theo `(block_size, splits)`, nối trực tiếp `d_draft_out_` vào `ws_.off_ids` và tích hợp vào `--serve`/`tools/server.py` (kèm snapshot ring `40 MiB` trong `SessionCache`). Giữ activation và KV BF16, không áp A8 của target cho assistant. Speculative verify chỉ bật ở greedy. Nếu có LoRA, drafter nhận tap từ target đã gắn adapter nhưng không nạp ma trận LoRA. Target xác minh block bằng cùng lịch Split-K LoRA như decode M=1. Khi từ chối tại vị trí vượt cửa sổ 2048, [MuseEngine](../src/engine.hpp) khôi phục đúng các slot SWA FP16 bị ghi tạm qua `dflash_restore_swa_slots_kernel` và lùi `PrefixState::rollback`, kết hợp `gemm_splitg_smallm` (`M=4/8/16`) và `fa2_t4_k32` (`pos >= 8K`, Global Q4). Đường target autoregressive độc lập không đổi mặc định.

### Prefill DFlash và checkpoint

Trong `--serve` khi cả hai ngân sách cache phiên đều bằng 0, assistant có thể bỏ qua các chunk chắc chắn nằm ngoài cửa sổ 2.048 token tại lần draft đầu. Với hậu tố mới dài `L` và chunk `C`, số token bỏ qua là `C × floor(max(0, L − 2048) / C)`. Các lớp target vẫn đọc toàn bộ hậu tố. Trong các chunk được bỏ qua, engine không thu tap và không chạy phép chiếu KV của assistant. Ngay trước chunk đầu cần giữ, đặt vị trí assistant bằng độ dài prefix tái sử dụng cộng số token bỏ qua. Vị trí RoPE tuyệt đối, địa chỉ trong vòng đệm và biên batch W4A16 vì vậy được bảo toàn.

Điều kiện cho phép cách này là `commit_context` chỉ chiếu tap của từng token, không đọc KV của token trước. Trước khi phát draft, bộ đệm đã được ghi đè đủ một vòng nếu có bỏ qua chunk. Khi dùng cache RAM hoặc VRAM, tính lại L từ đầu mỗi chunk tới điểm lưu kế tiếp hoặc cuối prompt, lấy mốc đến trước. Với vị trí tuyệt đối p và chu kỳ I, điểm lưu cách p một đoạn `C × ceil((I − p % I) / C)` vì server lưu sau chunk vượt mốc. Chỉ bỏ chunk hiện tại nếu L còn đủ cho chunk đó và 2.048 token sau nó. Khi tiếp tục chiếu, đặt lại vị trí tuyệt đối của drafter. Mỗi snapshot vì vậy có đủ KV. Khi huỷ, server xoá trạng thái đang chạy. Trường JSONL `dflash_skipped_prefill_tokens` chỉ đếm phần việc của assistant. `prefill_tokens_run` luôn đếm phần việc target.

Với `--kv-cache-tail-checkpoint`, nếu còn S token và S > C, giới hạn thêm L ở `C × floor((S − 1) / C)` để giữ đủ KV cho mốc trước chunk cuối. Tính từ vị trí đang chạy vì prefix khôi phục có thể lệch biên chunk.

## Mở rộng kiến trúc (`P8`–`P13`)

Các hướng nâng cấp kiến trúc nhằm khai thác phần cứng MI50 (`~17,5 GiB` HBM2 nhàn rỗi, tập lệnh `v_dot2_f32_f16`, occupancy `<= 64 VGPR` và trần công suất `178 W`) được đặc tả tại [Lộ trình tối ưu MI50](MI50_OPTIMIZATION_ROADMAP.md), sơ đồ [H01-mi50-execution-and-memory-hierarchy.drawio](diagrams/H01-mi50-execution-and-memory-hierarchy.drawio) cùng hai quyết định kiến trúc:

- [ADR-0002](adr/ADR-0002-tiered-kv-and-batched-decode.md) (**Đã chấp nhận**): Đã triển khai `P11-01..03` gồm phân tầng KV Session Cache (L1 HBM2 `VramSlab` pool qua `--kv-cache-vram-mib`, `logits` và assistant ring D2D, tràn LRU sang L2 Host RAM qua pool pinned `2 GiB` + `kv_scatter_gather_planes_kernel` xoay chunk tránh bank camping). `P11-04/05` (Continuous Batched Decode `B=1..8`) tạm hoãn cho cấu hình single-user `B=1`.
- [ADR-0003](adr/ADR-0003-prerepacked-container-v2.md) (**Đề xuất**): Dự thảo định dạng container `.mi50` v2 lưu sẵn tile 128 hàng (bao gồm `lm_head` đệm 64 hàng và assistant W4A16) với tương thích lùi `.mi50` v1 (`P12-02/03`); hiện chưa cấp thiết vì `repack_ms` trên `v1` chỉ tốn `~82 ms` sau khi hoàn tất `P12-04`.
