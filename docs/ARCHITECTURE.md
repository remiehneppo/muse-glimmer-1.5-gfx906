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
| [reference.py](../tools/reference.py) và [reference.cpp](../src/reference.cpp) | Trace CPU 52 lớp, tùy chọn tăng tốc projection bằng OpenMP |
| [kv.py](../tools/kv.py) và [trace.py](../tools/trace.py) | Q4 KV nhóm 32 và so từng điểm giữa hai fixture |
| [norm.hip.cpp](../src/norm.hip.cpp) và [bench_norm.py](../tools/bench_norm.py) | RMSNorm, A8 và tổng nhóm, chạy tách hoặc gộp. Đã kiểm 484 ca trên MI50 |
| [unpack.hpp](../src/unpack.hpp) và [unpack.hip.cpp](../src/unpack.hip.cpp) | Hàm tách mã dùng chung với grouped. Đã đo 32/64/128 bit trên MI50 |
| [gemv.hpp](../src/gemv.hpp) và [bench.hip.cpp](../src/bench.hip.cpp) | Ba nhánh GEMV M=1, tiled lanes, pipeline/prefetch và audit dot INT32 trên MI50 |
| [layout.hip.cpp](../src/layout.hip.cpp) | Đo tốc độ quét vocab giữa `mi50-v1` và `row_split_meta` trên MI50 |
| [gemm.hpp](../src/gemm.hpp), [gemm.hip.cpp](../src/gemm.hip.cpp) và [dispatch_gemm.hpp](../src/dispatch_gemm.hpp) | Kernel small-M (2/4/8) và GEMM prefill v2 (`16x64`/`32x64`/`64x64`, 0 spill, lên đến 24,5 TOPS) + bảng chọn kernel |
| [container.hpp](../src/container.hpp) và [workspace.hpp](../src/workspace.hpp) | Reader container `.mi50` v1 (kiểm SHA-256, layout) và cấp phát tĩnh VRAM weights/KV/scratch |
| [attention_kernels.hpp](../src/attention_kernels.hpp) và [attention.hip.cpp](../src/attention.hip.cpp) | QK norm, half-split RoPE FP64, SWA ring FP16, GQA dùng chung tile KV và split-K global trên MI50 |
| [kv_q4_kernels.hpp](../src/kv_q4_kernels.hpp) và [kv_q4.hip.cpp](../src/kv_q4.hip.cpp) | KV global Q4 nhóm 32 (`KvQ4Group` 20 B), kernel ghi/đọc tile dùng chung 1/2/4/8 head và benchmark đến 1M token trên MI50 |
| [lm_head_kernels.hpp](../src/lm_head_kernels.hpp) và [lm_head.hip.cpp](../src/lm_head.hip.cpp) | Embedding norm, softcap, LM head argmax gộp 8-lane trên MI50 (4 byte D2H) |
| [engine_kernels.hpp](../src/engine_kernels.hpp), [engine.hpp](../src/engine.hpp) và [muse_run.hip.cpp](../src/muse_run.hip.cpp) | Engine 52 lớp trên MI50: fusion `post_norm_res_pre_norm_a8`, SwiGLU 78-block, decode giữ trạng thái GPU, HIP Graphs và `--serve` |
| [verify_gpu_trace.py](../tools/verify_gpu_trace.py) và [chat.py](../tools/chat.py) | Đối chiếu trace 52 lớp GPU với chuẩn CPU và CLI sinh văn bản một lượt / `--interactive` |
| [fetch_assistant.py](../tools/fetch_assistant.py), [convert_assistant.py](../tools/convert_assistant.py) và [dflash_ref.py](../tools/dflash_ref.py) | Tải, đóng gói 107 section `.local/glimmer-assistant.mi50` (36 W4 + 45 BF16) và chuẩn BF16 NumPy DFlash-2 |
| [w4a16_kernels.hpp](../src/w4a16_kernels.hpp), [dflash_kernels.hpp](../src/dflash_kernels.hpp) và [dflash.hpp](../src/dflash.hpp) | Kernel W4A16/BF16, dynamic 2-tap grouped conv, SWA-2048 BF16, top-16 CandidateSelector, tap capture và rollback ring trên MI50 |
| [lora.hpp](../src/lora.hpp), [lora_kernels.hpp](../src/lora_kernels.hpp), [lora.cpp](../tests/lora.cpp) và [eval_lora_gpu.py](../tools/eval_lora_gpu.py) | Loader GGUF/PEFT ghim SHA-256, kernel HIP FP32 cho `embed_tokens`/`o_proj`/`down_proj`, tích hợp `PrefixKey`/`DecodeGraphKey` và đánh giá 12 cấu hình MI50 |
| [bench_input.py](../tools/bench_input.py) và [check_gemv.cpp](../src/check_gemv.cpp) | Tạo ca đo từ artifact và mô phỏng cây cộng trên CPU |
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
- **Projection.** [Chuẩn CPU](../tools/quant.py) tính `sx * Σg scale[g] * (dot_i32[g] + offset[g] * sum_i32[g])` với tích lũy ngoài nhóm FP32. Đây là chuẩn cho grouped. Meta và bf16_lut dùng chuẩn giải mã có làm tròn BF16. Dùng `meta` làm chuẩn duy nhất khi so độ chính xác và tốc độ giữa ba nhánh. Embedding chỉ giải mã hàng được chọn.

## Layout và kernel dự kiến

Converter ngoại tuyến tạo `glimmer-target.mi50`. Mỗi 256 weight dùng 128 byte mã và 4 byte metadata. Layout tham chiếu tách mảng mã và mảng cặp FP16 (scale, offset). Trong mỗi từ 32 bit, byte i chứa `q[i] | (q[i+4] << 4)` với i từ 0 đến 3. Hai phép tách nibble tạo hai toán hạng cho dot4. Layout 1 nối Q, K, V, gate theo thứ tự này. FFN xen gate hàng i rồi up hàng i, áp dụng cho cả mã và metadata. Embedding và lm_head có vùng riêng.

Định dạng thử nghiệm v1 dùng header 168 byte little-endian, revision 40 byte ASCII và 629 mục gồm 210 vùng mã, 210 vùng metadata và 209 norm BF16. Mỗi mục lưu tên UTF-8, dtype, shape, offset tuyệt đối và độ dài tính theo byte. SHA256 bảo vệ riêng phần đầu, bảng mục và từng vùng. Vùng dữ liệu bắt đầu tại bội số 4096, mỗi tensor tại bội số 256, padding bằng 0. Xem [mô tả trường](../tools/container.py) và [lệnh kiểm](BUILD.md#converter-cpu).

Định dạng trên đĩa phải có version, revision nguồn, checksum, shape, dtype, offset và chiều dài từng vùng. Ghi little-endian với offset tường minh, không ghi trực tiếp struct C++. Thử căn vùng dữ liệu 4096 byte và tensor 256 byte. Chốt layout sau benchmark, cho phép loader từ chối version không tương thích.

[MI50](https://rocm.docs.amd.com/en/docs-7.2.3/reference/gpu-arch-specs.html) có 60 CU, Wave64 và 64 KiB LDS/CU. Dùng C++20/HIP, tích vô hướng bằng `v_dot4_i32_i8`. Một wave thực hiện reduction trong các nhóm lane. Khi nhiều wave cùng tính một kết quả, dùng LDS và barrier trong workgroup hoặc tách kernel để gộp giữa các workgroup.

### Layout và chuyên biệt hóa theo shape

M là số hàng activation. N và K là số hàng và số cột của weight trước khi pack. Dùng template C++ cho các shape nóng, giữ kernel tổng quát cho M lẻ, phần dư và profile thiếu. Chỉ bỏ kiểm tra biên khi chứng minh tile phủ đúng shape.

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

### Ba nhánh GEMV giữ lại cho MI50

Ở cấu hình mặc định của bộ đo, mỗi workgroup 128 luồng xử lý bốn hàng. Trong một nhóm 256 trọng số, 32 lane mỗi hàng đọc 32 dword liên tiếp. Mỗi lane xử lý tám cột. Cây cộng theo bước 16, 8, 4, 2, 1 nằm trong nửa wave. Lane đầu cộng kết quả các nhóm. Ba nhánh A8 nhân sx một lần. Năm shape hiện tại đều có N chia hết cho 4.

| Nhánh | Tính trong một nhóm | Chuẩn kiểm trước khi đo |
|---|---|---|
| `meta` | Giải mã từng mã, làm tròn BF16 rồi nhân mã A8 trong FP32 | CPU meta |
| `grouped` | Hai dot4 có dấu mỗi lane, cộng INT32, hiệu chỉnh offset và scale sau reduction | CPU grouped, báo riêng sai lệch với meta |
| `bf16_lut` | 16 lane lập bảng BF16 mở rộng FP32 trong LDS, đồng bộ trước tra và trước ghi nhóm mới | CPU meta và khớp bit với HIP meta |

[Quy trình kiểm](BUILD.md#so-ba-nhánh-gemv) tách chi phí GEMV khỏi bước chuẩn bị A8. Trên MI50, nhánh `grouped` (`tiled_gemv` kết hợp `gemm_prefill`) đạt tốc độ cao nhất cả decode và prefill ([p2a-gemv-mi50-tradeoff.txt](results/p2a-gemv-mi50-tradeoff.txt), [p2c-gemm-mi50.jsonl](results/p2c-gemm-mi50.jsonl)).

### Số lane mỗi hàng của grouped

[Phép thử riêng](BUILD.md#so-số-lane-mỗi-hàng) giữ nguyên thứ tự áp offset, scale và phép cộng FP32. Với 8, 16 hoặc 32 lane mỗi hàng, mỗi lane lần lượt đọc 4, 2 hoặc 1 dword liên tiếp rồi cộng dot INT32 trong nhóm. Với 64 lane, hai nửa wave xử lý hai nhóm liên tiếp. Lane 0 lấy giá trị từ lane 32 rồi cộng nhóm chẵn trước, nhóm lẻ sau. Các K hiện tại có 16, 26 hoặc 78 nhóm. Mỗi workgroup 128 luồng xử lý lần lượt 16, 8, 4 hoặc 2 hàng. Cả năm N chia hết cho 16.

### Reduction và fusion FFN

So hai kernel trên cùng mã A8. Gọi D[g,l] là dot INT32 cục bộ của lane l trong nhóm g và S[g] là tổng A8 của cả nhóm.

- **Theo nhóm** — cộng D[g,l] bằng INT32 trước khi áp scale và offset như chuẩn CPU.
- **Cuối hàng** — mỗi lane tích lũy FP32 `scale[g] * D[g,l]`. Lane `g % 32` phụ trách nhóm g và cộng thêm `scale[g] * offset[g] * S[g]`. Cộng các lane của hàng rồi nhân sx. Kiểm cả nhóm chia qua nhiều vòng lặp. Đối chiếu dot cục bộ, sai số FP32 và thời gian, đặc biệt ở K=19968.

Giữ đường FFN tách kernel làm chuẩn. Thử lần lượt năm bước sau, đo từng lần gộp.

1. Gộp RMSNorm, lượng tử A8 và tổng nhóm sau khi đã có thống kê toàn hàng.
2. Ghép hàng gate/up, tính SwiGLU ngay khi có cả hai kết quả, lưu z và amax cục bộ.
3. Gộp amax trên đủ 19968 phần tử mỗi token rồi lượng tử z và tính tổng nhóm cho down.
4. Tính down và tổng bình phương cục bộ.
5. Gộp tổng bình phương, post-norm rồi cộng residual. Kiểm trace trước và sau từng điểm gộp.

### Autotuner gfx906

[Danh mục GEMV](../src/catalog.hpp) dùng chung cho mô phỏng CPU và bộ đo HIP. Mỗi cấu hình có ID phiên bản riêng. Khóa đầy đủ cần cả phép toán, M/N/K, layout, dtype và thông tin stack. Hiện hỗ trợ M=1 với năm shape của QKVG, O, gate/up, down và head. Dữ liệu `mi50-v1` dùng mã W4 xen kẽ, cặp scale/offset FP16, A8, tổng INT32 và đầu ra FP32.

| ID | Lane/hàng | Căn chỉnh mã W4 |
|---|---:|---:|
| `gemv.meta.v1`, `gemv.bf16_lut.v1`, `gemv.grouped.v1`, `gemv.grouped_row.v1` | 32 | 4 byte |
| `gemv.grouped.tile8.v1` | 8 | 16 byte |
| `gemv.grouped.tile16.v1` | 16 | 8 byte |
| `gemv.grouped.tile32.v1`, `gemv.grouped.tile64.v1` | 32 hoặc 64 | 4 byte |

Các địa chỉ metadata, A8, tổng nhóm và đầu ra phải khác 0 và căn 4 byte. Kiểm toàn bộ điều kiện trước khi chạy. Phiên bản tile32 chuyên biệt theo K có ID riêng so với grouped tổng quát. [Cách kiểm danh mục](BUILD.md#danh-mục-kernel-gemv) bao gồm thử đường dự phòng Meta.

[Bộ đo GEMV](BUILD.md#autotuner-gemv-gfx906) giới hạn ở 24 cấu hình cho mỗi shape. Bốn kernel cơ sở giữ 128 luồng. Bốn kernel tile dùng chung mã máy cho các workgroup 64, 128 và 256 luồng, tính chỉ số hàng từ blockDim.x. Mỗi cấu hình được nhận diện bằng ID kernel, số luồng, unroll và prefetch. Tên ứng viên có hậu tố @64 hoặc @256 khi khác 128 luồng. Với tile32 và 128 luồng, thử đủ chín cặp unroll 1/2/4 và prefetch 0/1/2. Cặp (1,0) dùng lại kernel tile32. Tám biến thể còn lại có hậu tố `@128-uU-pP`, với U là số nhóm mỗi vòng và P là số nhóm đọc trước. Giới hạn ở tile32 để tách ảnh hưởng của vòng K và kiểm soát kích thước binary. Bộ lọc từ chối các giá trị chưa biên dịch. Các lựa chọn còn lại trong bảng là kế hoạch mở rộng.

Sinh tổ hợp hợp lệ theo tài nguyên và shape. Đo từng nhóm tham số trước khi phối hợp các cấu hình tốt.

| Tham số | Ứng viên ban đầu |
|---|---|
| Lane/hàng và hàng/wave | 8, 16, 32, 64 lane tương ứng 8, 4, 2, 1 hàng khi chia đều Wave64 |
| Workgroup và vector load | 64, 128, 256 thread · 64 hoặc 128 bit nếu đủ căn chỉnh |
| Vòng K | Unroll 1, 2, 4 · prefetch trước 0, 1, 2 tile |
| Dữ liệu | A8 qua cache hoặc LDS · metadata tách hoặc xen kẽ · hai cách reduction |
| Tile GEMM (M × N) | 32×64, 64×64, 64×128 |

Loại cấu hình vượt LDS, sai căn chỉnh, sai shape hoặc sai kết quả trước khi xếp hạng. Ghi VGPR, SGPR, scratch và spill. So thời gian cả bước có A8 và chi phí chuyển layout. Giới hạn số specialization theo lợi ích đo được và kích thước binary.

[Profile GEMV](BUILD.md#profile-và-dispatch-gemv) dùng lược đồ `mi50.gemv.strict.v1`. Bộ đo gửi thông tin thiết bị, stack, flags, Wave64, revision model, layout, dtype, seed, số lượt làm nóng và op cùng M/N/K sau khi nạp ca. Python kiểm checksum JSON, kích thước và SHA-256 của binary, sau đó tính lại thứ hạng từ các lượt đo. Chỉ gửi ID kernel có phiên bản và tham số đã chọn về bộ đo. Profile thiếu, hỏng hoặc khác môi trường sẽ chọn Meta.

[Thử nghiệm layout W4](BUILD.md#kiểm-layout-w4-trên-cpu) chạy riêng trên RAM. Các biến thể theo nhóm hoặc tách metadata chưa có ID trong container và chưa tham gia dispatch. Embedding và LM head có cùng shape nhưng lấy từ hai bộ trọng số riêng. Chỉ chia sẻ vùng mã giữa các layout của cùng ma trận khi thứ tự vật lý của mã giữ nguyên.

C++ kiểm ID trong danh sách đã biên dịch, căn chỉnh bộ đệm và giới hạn tài nguyên. Nếu ứng viên bị loại hoặc lệch bit trên đầu vào hiện tại, bộ đo giữ kết quả Meta. Nếu chính Meta không tương thích, bộ đo dừng.

## Graph target

[Trace CPU](BUILD.md#trace-cpu-52-lớp) chạy từ Safetensors. Các nhánh dùng chung A8, activation trung gian và residual FP32, KV local làm tròn BF16 và KV global Q4 nhóm 32. Nhánh `meta` giải mã trọng số projection trong FP32, làm tròn BF16 rồi nhân với mã A8. Nhánh `grouped` tích lũy dot INT32 và hiệu chỉnh offset theo nhóm, bỏ cast BF16 của trọng số projection. Các nhánh nhân sx sau tích lũy, dùng cùng embedding BF16. Đây là chuẩn CPU theo recipe, chưa đối chiếu toàn graph với runtime chính thức hay đường nạp .mi50 trên GPU.

Nhánh [bf16_lut](BUILD.md#giữ-bước-làm-tròn-bf16-bằng-bảng-tra) tính bảng 16 phần tử tạm cho mỗi nhóm 256 trọng số. Mục q lưu giá trị FP32 của `BF16((q + offset) × scale)`, làm tròn gần nhất, hòa chọn chẵn. Tra bảng theo mã INT4 rồi dùng cùng thứ tự nhân và cộng FP32 với nhánh meta. Bảng không ghi vào artifact. Cách này giữ phép làm tròn trên từng trọng số, đánh đổi lợi thế của dot INT32 trong nhánh grouped.

Bốn norm có trọng số trong mỗi block dùng hệ số 1 + weight. Final norm dùng weight trực tiếp. Embedding và QK norm không có trọng số.

1. Tra embedding, chuẩn hóa rồi vào 52 block. Xử lý hệ số RMSNorm centered đúng một lần. Epsilon thường 1e-5, post-norm 1e-8.
2. Sau input norm, lượng tử A8 chung cho Q/K/V/gate. GQA 32 Q và 2 KV head, mỗi head 128 chiều. Chuẩn hóa Q/K theo head, áp hệ số Q 3,87 đúng một lần. Giữ thứ tự half-split của Meta.
3. Block đánh số từ 0. Block có `i % 4 == 3` dùng global NoPE. 39 block còn lại dùng RoPE theta 500000 và cửa sổ 2048. Nhân kết quả attention với sigmoid(gate) trước A8 và O. Post-norm rồi cộng residual.
4. Pre-FFN norm → A8 → gate/up → SwiGLU → A8 → down → post-norm → residual. Sau block cuối, final norm → A8 → lm_head, áp output multiplier 0,19611613513818404 và softcap 20. Kiểm tra từng điểm với graph tham chiếu trước khi fuse.

### LM head và sampling

Prefill thông thường chỉ chiếu vị trí cuối. Khi cần trace, chấm PPL hoặc verify, trả đủ các vị trí cần thiết. Greedy gộp projection với argmax cục bộ rồi chọn toàn cục sau multiplier và softcap, hòa chọn ID nhỏ hơn. Sampling chạy top-k và lấy mẫu trên GPU theo cấu hình đã hỗ trợ, dùng đường logits đầy đủ nếu phép lọc cần cả phân phối. Giữ trạng thái RNG và token trên GPU, chỉ trả ID khi sinh thường. So với logits đầy đủ trên cùng dữ liệu và seed.

### Lịch chạy

Khởi đầu bằng một HIP stream, cấp phát workspace trước decode, không cấp phát hay đồng bộ host theo layer. Truyền vị trí, độ dài và trạng thái sampler qua buffer thiết bị. Đo khoảng trống giữa launch trước khi thử HIP Graphs với shape cố định. Khi shape, địa chỉ hoặc cấu hình thay đổi, dùng đường chạy thường hoặc capture lại. Chỉ thử persistent kernel nếu vẫn còn chi phí điều phối đáng kể sau các bước trên.

## Thiết kế KV và ngữ cảnh

Chuẩn Meta dùng BF16 cho SWA và fractional Q4 nhóm 32 cho global, K sau QK norm và V sau projection. Trên MI50 đo FP16 toàn bộ trước, sau đó thay riêng global bằng Q4. Kiểm chứng sai lệch khi thay BF16 bằng FP16.

[Plan](../src/plan.hpp) cấp SWA `min(capacity, 2048 + chunk)` slot mỗi lớp để ghi trước chunk mà vẫn giữ lịch sử. [Key ranges](../src/attention.hpp) tách tối đa hai vùng khi vòng đệm quay đầu. Global giữ toàn bộ prefix. Tại 1.048.576 token, riêng 13 lớp global cần 13 GiB FP16 hoặc 4,0625 GiB Q4 (20 byte/32 giá trị). Đây là dự toán payload. Khả năng chạy còn phụ thuộc workspace, băng thông và chất lượng.

### GQA và prefix cache

- **Chia sẻ KV.** Cho 1, 2, 4 hoặc 8 Q head cùng KV head dùng chung tile trong workgroup. Với Q4, thử giải mã một lần rồi dùng lại. Kết hợp chia đoạn global và gộp softmax bằng max, tổng mũ và tổng vector có trọng số của từng đoạn. So với một head/workgroup theo context, kiểm mặt nạ, LDS, VGPR, số workgroup và thời gian.
- **Tái sử dụng trong phiên.** Lưu chuỗi ID đã thực sự ghi KV và vị trí tuyệt đối. Chỉ xử lý hậu tố nếu toàn bộ lịch sử đã ghi là tiền tố chính xác của prompt mới và model, tokenizer, chế độ KV còn khớp. Token vừa lấy mẫu nhưng chưa ghi KV vẫn thuộc hậu tố. Nếu hậu tố rỗng, dùng lại logits cuối hợp lệ hoặc tính lại. Nếu prompt ngắn hơn, phân nhánh, đổi cấu hình hoặc reset, xóa trạng thái và tính lại. Không lùi con trỏ qua dữ liệu SWA đã bị ghi đè. Hoãn snapshot và chia sẻ nhiều phiên.

[PrefixState](../src/prefix.hpp) đã được tích hợp vào [MuseEngine](../src/engine.hpp) cùng KV GPU, hỗ trợ tái sử dụng hậu tố trên SWA ring/global qua các lượt `--serve` và kiểm chứng trên MI50 ([p3c-prefix-reuse-mi50.json](results/p3c-prefix-reuse-mi50.json)). `prepare` trả số token có thể dùng lại; nếu trả 0, engine bắt đầu lại từ vị trí 0. Chỉ đọc logits đã lưu khi toàn bộ prompt trùng với lịch sử và logits còn hiệu lực. Mỗi lần `forward` ghi tối đa một chunk và cập nhật metadata sau khi callback ghi KV thành công.

## Adapter LoRA tùy chọn

[Thiết kế P7](tickets/P7-adapters.md) giữ nguyên mã INT4, scale, offset và checksum của artifact gốc. Nạp tối đa một adapter tại một thời điểm trên cả CPU ([adapters.py](../tools/adapters.py)) và MI50 ([lora.hpp](../src/lora.hpp), [lora_kernels.hpp](../src/lora_kernels.hpp)), mặc định tắt. Phạm vi đọc GGUF giới hạn ở hai adapter đã ghim SHA-256 (`AtomicChat` rank 1 có embedding delta và `mrfakename` rank 2), còn `meepen` đọc PEFT Safetensors + `adapter_config.json` (rank 8).

Với vector cột x, dùng `y = W4A8(x) + s × B(Ax)` trực tiếp trên activation FP32 trước khi lượng tử A8 (`d_attn_out` cho `o_proj`, `d_swiglu` cho `down_proj`), giữ nguyên nhánh W4A8 gốc. Trên GPU, [lora.hpp](../src/lora.hpp) pre-transpose ma trận `B` về `[rank, rows]` để kernel `lora_b_add_kernel` đọc coalesced và `lora_a_proj_kernel<8>` quét `x` một lượt bằng `float4`. Với `AtomicChat`, `embed_lookup_lora_norm` cộng phần delta embedding theo ID trước khi chạy RMSNorm không trọng số (`eps=1e-5`). [lora.hpp](../src/lora.hpp) tự tính lại hệ số `s` giống [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/d8c5a344f5c090eb2bbccdf43659911ca369a850/src/llama-adapter.h#L52-L57) (dùng `strength * alpha / rank` khi `alpha != 0`, hoặc `strength` khi `alpha == 0`).

Cả [PrefixState](../src/prefix.hpp) lẫn `DecodeGraphKey` trong [MuseEngine](../src/engine.hpp) đều gắn danh tính adapter (`AdapterKey{revision, sha256, "hip-fp32-v1", lora_scale_}` khi `lora_scale_ != 0`, ngược lại `nullopt`). Khi tắt hoặc `strength = 0`, nhánh LoRA bị bỏ qua hoàn toàn (0 launch phụ, khôi phục đúng đường gốc và prefix tương thích); khi đổi adapter hoặc `strength`, engine tự hủy KV/prefix cũ và tái dựng `hipGraphExec_t` tách biệt, đồng thời không truyền sang drafter DFlash-2 (`--assistant`). Kết quả parity và 12 cấu hình MI50 xem tại [p7-lora-parity-mi50.json](results/p7-lora-parity-mi50.json) và [p7-lora-eval-mi50.json](results/p7-lora-eval-mi50.json).

## Thiết kế drafter W4A16 tùy chọn

[meta-models/Muse-Glimmer-1.5-30B-INT4-assistant tại 1966a87](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/blob/1966a87abdb368b106ae19d1382667ecf6d0b928/packed_quant_config.json) có 36 ma trận W4, 45 tensor BF16, activation và KV BF16. Đóng gói riêng thành `.local/glimmer-assistant.mi50` (107 section), tái sử dụng trực tiếp `embed_tokens` và `lm_head` trên VRAM từ target (`muse-run` chỉ tốn thêm ~1,8 GiB cho trọng số assistant, 40 MiB BF16 SWA-2048 KV và ~15 MiB scratch). [Config DFlash-2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/blob/1966a87abdb368b106ae19d1382667ecf6d0b928/config.json) dùng block 16 (và cấu hình thử nghiệm block 8), tap sau các block `0, 12, 24, 36, 48` (tức đầu vào lớp `1, 13, 25, 37, 49`), dynamic 2-tap grouped conv (clamp ở đầu block), attention hai chiều trong block + SWA-2048 BF16, và `CandidateSelector` top-16. Giữ activation và KV BF16, không áp A8 của target cho assistant. Speculative verify chỉ bật ở greedy; khi từ chối tại vị trí vượt cửa sổ 2048, [MuseEngine](../src/engine.hpp) khôi phục đúng các slot SWA FP16 bị ghi tạm qua `dflash_restore_swa_slots_kernel` và lùi `PrefixState::rollback`, dùng chung bảng chọn `Prefill8x*`/`Prefill16x*` bit-exact trong [dispatch_gemm.hpp](../src/dispatch_gemm.hpp). Đường target autoregressive độc lập không đổi mặc định.
