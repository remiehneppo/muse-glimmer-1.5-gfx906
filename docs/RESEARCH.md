# Muse-Glimmer 1.5 trên Vega20

**Phạm vi nguồn** — llama.cpp, GGML, Furnace và muse-inference là prior art và đối chứng ngoài. [Kiến trúc độc lập](ARCHITECTURE.md) quy định hành vi sản phẩm. Các điều kiện FA, ISWA, hipBLAS và cờ build bên dưới chỉ thuộc engine được dẫn nguồn.

Đối chiếu ngày 21/12/2026. VERIFIED là thông tin đọc từ hiện vật hoặc nguồn dẫn. DERIVED là phép tính từ các dữ liệu đó. HYPOTHESIS cần thử trên máy. MEASURED chỉ dùng với log thực nghiệm. Đã có [phép đo sai số CPU](RESEARCH.md#cpu-w4a8) trên mẫu nhỏ. Chưa có số đo MI50.

## VERIFIED · Trọng số

[GGUF Unsloth](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/ed6648bec6218743a833b54606b4ab8a6fce0d87/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf) v3 có 35 metadata entries. Đã đọc header và mẫu Q/K norm block 0 qua HTTP Range. Chưa hash toàn file. [CSV](../muse-glimmer-ud-q4_k_xl-tensors.csv) ghi offset byte tuyệt đối, ne0 là chiều liên tục. Có 418 ma trận Q4_K và 313 vector F32, tổng 731 tensor trong 15.686.273.120 byte gồm header 13.123.680 byte tính cả padding. Không suy dtype từ hậu tố XL ở revision khác.

[Config](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B/blob/a3695f989bc94d62ae63c59293f28e53c0a186de/config.json) · [Transformers](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py) · [Graph llama.cpp](https://github.com/ggml-org/llama.cpp/blob/6a72ead8115d17ffe8d37bd32d49cd1135548f96/src/models/muse-glimmer.cpp).

| Tensor GGUF | ne0 × ne1 | Số lượng |
|---|---|---|
| token_embd, output độc lập | 6656 × 202048 | 2 |
| attn_q, attn_gate | 6656 × 4096 | 104 |
| attn_k, attn_v | 6656 × 256 | 104 |
| attn_output | 4096 × 6656 | 52 |
| ffn_gate, ffn_up | 6656 × 19968 | 104 |
| ffn_down | 19968 × 6656 | 52 |
| attn_norm, post_attention_norm, ffn_norm, post_ffw_norm và output_norm | 6656 | 209 |
| attn_q_norm, attn_k_norm | 128 | 104 |

## VERIFIED · Thứ tự phép toán

Đặt R(x,e,w) = x · rsqrt(mean(x²)+e) ⊙ w. Dùng FP32 cho reduction. Epsilon mặc định 1e-5, post norm 1e-8. Với centered RMSNorm trong checkpoint gốc, hệ số là 1+w. Khi đọc GGUF dùng trực tiếp vector theo graph đã chuyển đổi. Khởi tạo x = R(embedding[id],1e-5,1).

Mỗi nhóm g=0..12 gồm block 4g, 4g+1, 4g+2 local và 4g+3 global. Mọi projection text đều không bias. Với mỗi block thực hiện tuần tự:

1. u = R(x,1e-5,attn_norm). Tính Q,K,V,G bằng bốn ma trận nhân u. Reshape Q thành 32×128, K và V thành 2×128.
2. R theo chiều 128 cho Q và K. Mẫu GGUF block 0 đã chứa Q scale 3,87 và K scale 1. Local xoay cặp Q,K theo vị trí tuyệt đối p, góc p·500000^(-2i/128), i=0..63 theo layout RoPE của graph. Global bỏ xoay.
3. Head h đọc KV head floor(h/16). Điểm tại t là dot(Qh,Kt)/√128. Softmax chỉ trên t từ max(0,p−2047) đến p cho local hoặc 0 đến p cho global. Lấy tổng V có trọng số rồi nối các head thành A.
4. h₁ = x + R(Wo(A ⊙ sigmoid(G)),1e-8,post_attention_norm). Gate có 4096 phần tử, đặt trước Wo.
5. v = R(h₁,1e-5,ffn_norm). z = SiLU(Wgate v) ⊙ (Wup v), SiLU(a)=a·sigmoid(a).
6. x tiếp theo = h₁ + R(Wdown z,1e-8,post_ffw_norm). Sau 52 block tính l = Woutput R(x,1e-5,output_norm). Logits = 20·tanh(0,196116135·l/20).

Vision dùng mmproj riêng (BF16, Q8_0 hoặc Q4_K_M). Patch 2×14×14×3 → 1536, nội suy lưới vị trí 32×32, LayerNorm. Trong 50 block, full ở 3,7,…,47 và 49, còn lại attention cửa sổ. Có 16 head × 96, attention không causal, hai nhánh pre-LayerNorm và residual, MLP 1536→8960→1536 dùng GELU. Sau norm, gộp không gian 2×2 thành 6144, qua hai linear 4096 mỗi bước có GELU, chiếu 6656 rồi RMS trước chèn vào chuỗi. CSV không kiểm kê mmproj.

## VERIFIED · Phần cứng và phần mềm

[AMD MI50](https://www.amd.com/en/support/downloads/drivers.html/accelerators/instinct/instinct-mi-series/instinct-mi50-32gb.html) Vega20 gfx906 có 60 CU × 4 SIMD16, 3840 lane vật lý, Wave64. Mỗi CU chia sẻ 64 KiB LDS. SALU/SGPR giữ địa chỉ và hằng đồng nhất, VALU/VGPR xử lý từng lane. L1/L2 giúp tái dùng activation, HBM2 32 GB cung cấp khoảng 1 TB/s đỉnh. 300 W TDP, theo dõi nhiệt và clock khi chạy dài. Đỉnh FP16/FP32/FP64 lần lượt 26,5/13,3/6,6 TFLOPS, INT8 53 TOPS.

[ISA LLVM](https://releases.llvm.org/14.0.0/docs/AMDGPU/AMDGPUAsmGFX906.html) có v_dot2_f32_f16, v_dot4_i32_i8, packed FMA và DPP. Không có MFMA. Đường W4A8 dùng dot4 sau khi mở rộng các mã weight 0..15 vào byte.

Xem [ma trận ROCm cho MI50](ROCM_MI50.md) để phân biệt thông số GPU, phạm vi hỗ trợ, build và runtime. Thử 7.14.0 cùng 6.4.3 và môi trường đang có.

## DERIVED · Mô hình chi phí

Tổng ne0·ne1 là 27.854.794.240. FFN có 3·6656·19968·52 = 20.733.493.248 trọng số, chiếm 11.662.589.952 byte. Trừ embedding khỏi payload còn 14.916.681.728 byte, FFN chiếm 78,2%. Mỗi token cần thêm một hàng embedding 3744 byte. Khoảng 53 GOP dense/token tương đương 3,55 op/byte, dưới điểm cân bằng FP16 26,5 op/byte. Decode có khả năng nghẽn đọc hoặc unpack. Prefill tái dùng trọng số qua nhiều cột nên cần đo GEMM riêng.

KV FP16 mỗi layer/token = 2·2·128·2 = 1024 byte. Với C token, B = 1024·(39·min(C,2048)+13·C). Tính cả hàng embedding vừa đọc, trần gần đúng = 10¹²/(14.916.685.472+B) nếu đọc mỗi byte một lần, không tính scratch và launch.

| C | KV GiB | tok/s lý tưởng |
|---|---:|---:|
| 8192 | 0,178 | 66,2 |
| 32768 | 0,482 | 64,8 |
| 131072 | 1,701 | 59,7 |
| 524288 | 6,576 | 45,5 |
| 1048576 | 13,076 | 34,5 |

Ở 1M, file và KV chiếm khoảng 27,69 GiB trước workspace. Full attention prefill vẫn tăng bậc hai. Không cam kết 1M khả dụng.

## HYPOTHESIS · Đối chiếu tùy chọn T01

Đo [MMVQ](https://github.com/ggml-org/llama.cpp/blob/6a72ead8115d17ffe8d37bd32d49cd1135548f96/ggml/src/ggml-cuda/mmvq.cu) trước. Nhánh Vega20 Q4_K chọn ne11 ≤ 5 trong hàm quyết định MMVQ. Trace dispatch thật tại 5 và 6. Đối chiếu [MMQ](https://github.com/ggml-org/llama.cpp/blob/6a72ead8115d17ffe8d37bd32d49cd1135548f96/ggml/src/ggml-cuda/mmq.cuh), [layout](https://github.com/ggml-org/llama.cpp/blob/6a72ead8115d17ffe8d37bd32d49cd1135548f96/ggml/src/ggml-common.h), [dot](https://github.com/ggml-org/llama.cpp/blob/6a72ead8115d17ffe8d37bd32d49cd1135548f96/ggml/src/ggml-cuda/vecdotq.cuh). Trong core độc lập, thử tối ưu FFN trước, sau đó chia sẻ KV theo nhóm query và giảm launch. Tham khảo [FlashAttention](https://github.com/Dao-AILab/flash-attention), [Flash-Decoding](https://pytorch.org/blog/flash-decoding/) và [FlashInfer](https://github.com/flashinfer-ai/flashinfer) cho thuật toán, kiểm tra hỗ trợ thiết bị trước khi dùng binary.

## Kiểm tra lại hiện vật và nguồn model

Đọc lại byte 0–13.123.679 của GGUF đã ghim, SHA256 phần này là `e9d70ae23254f1115229549006d8c8a48af76df94a811e3e5d294cbb676ce963`. Khớp tên, dtype, shape, offset của cả 731 mục với CSV. Kiểm tra kích thước Q4_K 144 B/256 và F32 4 B, không hở hay chồng vùng dữ liệu. [LFS công bố](https://huggingface.co/api/models/unsloth/Muse-Glimmer-1.5-30B-GGUF/tree/ed6648bec6218743a833b54606b4ab8a6fce0d87) SHA256 toàn file `638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa`. Phải hash bản tải tại T03. Nhãn 30B bao gồm ngữ cảnh sản phẩm đa phương thức, header text ghi 28B. Dùng số phần tử thực để tính chi phí.

- GGUF có gpt2/BPE, pre=inkling2, 439802 merges, add_bos=true. [Generation config Meta](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/raw/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/generation_config.json) dừng tại EOS 200001 và EOT 200008, BOS 200000, PAD 200018. Kiểm tra EOM 200007 riêng với tool call. [Template](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/raw/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/chat_template.jinja) có ngày động và mặc định xhigh. Ghim ngày, reasoning_effort, tools, add_generation_prompt và đối chiếu token sau render. Tránh BOS kép. Greedy là chế độ kiểm thử.
- [Graph llama.cpp](https://github.com/ggml-org/llama.cpp/blob/6a72ead8115d17ffe8d37bd32d49cd1135548f96/src/models/muse-glimmer.cpp) dùng pattern RoPE theo SWA, [loại NORM](https://github.com/ggml-org/llama.cpp/blob/6a72ead8115d17ffe8d37bd32d49cd1135548f96/src/llama-model.cpp#L3473-L3507) ghép phần tử kề nhau trên layout GGUF. Block cuối có thể gather hàng được yêu cầu sau SDPA, trước gate và Wo. Khi verify nhiều token phải yêu cầu đủ logits. Ghép QKVG vô điều kiện ở prefill có thể tính thừa gate.
- [Meta INT4 QAD](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/916bf4e6737f6e99751310a7d4c569f21da516aa/README.md) mô tả weight bất đối xứng g256, activation INT8 động theo token, KV global INT4 bất đối xứng g32, local FP16/BF16. GGML Q8_1 theo nhóm 32 là phép tính khác. Mẫu 4096 B đầu output.weight ở Meta (offset 769591712) và UD (13123680) có SHA khác nhau. Giữ UD cho mọi phép so backend. Nếu thử Meta thì lập baseline và kiểm chất lượng riêng. Không chuyển số liệu QAD sang UD.
- [muse-inference ROCm](https://github.com/meta-models/muse-inference/blob/3b5f4d2c176cfd2a0e26d38f4eef993bda743196/docs/rocm.md) mô tả wheel ROCm 10.0, không liệt kê gfx906. Dùng tham khảo DFlash và quantization. [Unsloth revision mới](https://huggingface.co/api/models/unsloth/Muse-Glimmer-1.5-30B-GGUF/tree/3fd47b689ebdc2e160b537717cae869a85e1811a) giữ SHA target và có drafter DFlash Q4_K_M 1.883.987.232 B. Phải chứng minh target/drafter tương thích và đo chi phí trước khi chọn.

## Prior art và quyết định đầu tư

[MMVQ upstream](https://github.com/ggml-org/llama.cpp/blob/6a72ead8115d17ffe8d37bd32d49cd1135548f96/ggml/src/ggml-cuda/mmvq.cu#L478-L493) đã tune trên MI50, có đường fusion GLU. [Furnace](https://github.com/sixvolts/llamacpp-gfx906-furnace/blob/6546e4ab6cf7008c043344dcbae5a47a4f4be74e/README.md) đã triển khai DPP, repack ba vùng, dot4 và Gate/Up. Tác giả báo Gemma 4 31B dense tg128 từ 22,4 lên 27,9 tok/s trên một MI50. Khác model, nền mã và độ sâu, chỉ đủ để ưu tiên phép thử. Không dùng mức tăng này làm dự báo Muse.

Theo [layout](https://github.com/sixvolts/llamacpp-gfx906-furnace/blob/6546e4ab6cf7008c043344dcbae5a47a4f4be74e/ggml/src/ggml-cuda/repack-gcn.cu#L27-L71), mỗi hàng Q4_K tốn 18·(K/32 + pad) + 4·K/256 byte với pad=1 khi K/32 là lũy thừa hai. FFN từ 144 lên 148 B/block, thêm 308,95 MiB cho 52 layer. Wo K=4096 còn thêm 18 B/hàng. [Đường nhiều cột](https://github.com/sixvolts/llamacpp-gfx906-furnace/blob/6546e4ab6cf7008c043344dcbae5a47a4f4be74e/ggml/src/ggml-cuda/repack-gcn.cu#L5213-L5247) có nhánh 2–16. REPACK=0 còn thay đổi fusion. Đo theo cặp trong từng engine, không gán mọi chênh lệch cho layout.

## Độ nhạy của decode một token

Với W=14.916.685.472 B gồm hàng embedding, đặt r là hệ số đọc KV từ HBM so với payload B. Mô hình thời gian tối thiểu (W+rB)/BW giả định stream trọng số một lần, chưa tính repack, launch, sampling hoặc ghi. Các r là kịch bản, cache có thể hấp thụ đọc lặp. Cột cấp phát theo [ISWA upstream](https://github.com/ggml-org/llama.cpp/blob/6a72ead8115d17ffe8d37bd32d49cd1135548f96/src/llama-kv-cache-iswa.cpp#L69-L81), một sequence, ubatch=512, kv_size=C, swa_full tắt.

| C | KV cấp phát GiB | tok/s r=4 tại 1 TB/s | tok/s r=16 | GB/s cần cho 40 / 50 với r=1 |
|---|---:|---:|---:|---:|
| 8192 | 0,197 | 63,78 | 55,65 | 604 / 755 |
| 32768 | 0,501 | 58,86 | 43,09 | 617 / 772 |
| 131072 | 1,720 | 45,00 | 22,65 | 670 / 837 |
| 524288 | 6,595 | 23,17 | 7,82 | 879 / 1099 |
| 1048576 | 13,095 | 14,07 | 4,17 | 1158 / 1448 |

Ở 8K, 40/50 tok/s cho phép 25/20 ms mỗi bước. Nếu riêng FFN đạt 650 GB/s hữu ích, nó đã tốn 17,94 ms. Phần còn lại gồm hơn 3,25 GB trọng số nên 50 tok/s bất khả thi trong kịch bản tuần tự này ngay cả khi phần còn lại đạt 1 TB/s. Với 128K, r=16 làm KV vượt chi phí trọng số. Vì thế cần profile cả 8K và 128K trước khi cân nhắc attention. Nếu không có counter HBM, báo độ dốc ms/token theo C và trace, không kết luận r từ dung lượng cấp phát.

Dùng [ngân sách pp512](#pp512) theo số hàng logits thực, tách LM head khỏi 52 block. Không đồng nhất với đỉnh INT8. Với 13 global, số cặp causal mỗi head là 13·C·(C+1)/2, từ 128K đến 1M tăng gần 64 lần. Ước lượng TTFT từ các chunk có depth tăng dần trước khi chạy dài.

## KV Q8_0 và prefill trên MI50

**Hai quyết định cần đo độc lập.** KV Q8_0 để giảm bộ nhớ thường trú và có thể giảm thời gian đọc khi decode. GEMM Q4_K × INT8 theo [K03](KERNEL_SPEC.md) để tận dụng dot4 và tái sử dụng weight trong prefill. Bật Q8_0 cho KV không tự thay đổi GEMM của FFN. Cờ GGML_CUDA_REPACK_Q8_0 của Furnace dành cho weight.

### Chi phí cache ISWA của đối chứng ngoài

[block_q8_0](https://github.com/ggml-org/llama.cpp/blob/6a72ead8115d17ffe8d37bd32d49cd1135548f96/ggml/src/ggml-common.h#L274-L279) gồm 32 mã INT8 và một scale FP16. Chiều head 128 vừa 4 block, 136 B/head. Hai KV head cho mỗi K và V cần 544 B/layer/token, giảm 46,875% so với 1024 B. Nếu chỉ nén K hoặc V thì cần 784 B. Số cell theo ISWA, một sequence, S=C, U=512, swa_full tắt. Đơn vị GiB, chưa gồm workspace, metadata ngoài block hay padding allocator.

| C | FP16 | Q8 cả K,V | Tiết kiệm | Q8 global, FP16 local | Tăng tok/s theo mô hình r=1 |
|---|---:|---:|---:|---:|---:|
| 8192 | 0,197 | 0,105 | 0,092 | 0,149 | 0,60% |
| 32768 | 0,501 | 0,266 | 0,235 | 0,311 | 1,60% |
| 131072 | 1,720 | 0,914 | 0,806 | 0,958 | 5,39% |
| 524288 | 6,595 | 3,504 | 3,092 | 3,548 | 17,73% |
| 1048576 | 13,095 | 6,957 | 6,138 | 7,001 | 29,41% |

Cột cuối là (W+B)/(W+544·B/1024)−1 với B hữu ích ở bảng đầu, cùng băng thông, không tính lượng tử, xoay, giải mã hoặc đọc lặp. Đây là kịch bản để kiểm tra độ nhạy, không phải dự báo hay giới hạn mức tăng thực tế. Ở 8K, chỉ tiết kiệm khoảng 89,5 MB đọc mỗi bước nếu r=1, tương đương 0,089 ms tại 1 TB/s. Chỉ vài phép phụ đã có thể xóa lợi ích này. Với GQA 16:1, đo khả năng dùng lại KV trước khi kết luận.

[ISWA upstream](https://github.com/ggml-org/llama.cpp/blob/6a72ead8115d17ffe8d37bd32d49cd1135548f96/src/llama-kv-cache-iswa.cpp#L94-L108) truyền cùng type_k và type_v cho cả hai cache. Với đối chứng ngoài T01, thử Q8 toàn bộ bằng cờ sẵn có trước. Với U=512 và S≥2560, giữ local FP16 chỉ tốn thêm 45,70 MiB so với Q8 toàn bộ. Không sửa engine ngoài để thử cấu hình tách dtype. Core riêng có thể chọn dtype ngay trong lịch local/global.

### Các đường thực thi của llama.cpp và Furnace

- V lượng tử yêu cầu FA trong [upstream](https://github.com/ggml-org/llama.cpp/blob/6a72ead8115d17ffe8d37bd32d49cd1135548f96/src/llama-context.cpp#L4989-L5024) và [Furnace](https://github.com/sixvolts/llamacpp-gfx906-furnace/blob/6546e4ab6cf7008c043344dcbae5a47a4f4be74e/src/llama-context.cpp#L4788-L4802). [CMake](https://github.com/ggml-org/llama.cpp/blob/6a72ead8115d17ffe8d37bd32d49cd1135548f96/ggml/CMakeLists.txt) mặc định có q8_0-q8_0 và f16-f16. Cặp hỗn hợp cần xác minh template riêng.
- [Dispatch HIP](https://github.com/ggml-org/llama.cpp/blob/6a72ead8115d17ffe8d37bd32d49cd1135548f96/ggml/src/ggml-cuda/fattn.cu#L1126-L1183) có thể dùng vector với ít query hoặc tile kèm chuyển K,V sang FP16, kể cả nhánh sparse khi đủ điều kiện. Materialize cả cache mỗi bước có thể làm tổng byte đọc/ghi tăng. Kiểm cả [xoay Hadamard](https://github.com/ggml-org/llama.cpp/blob/6a72ead8115d17ffe8d37bd32d49cd1135548f96/src/llama-kv-cache.cpp#L300-L346) khi lượng tử. Giữ cấu hình mặc định khi khảo sát, ghi log thực. Không bỏ xoay một phía hay dùng lại cache khác cấu hình.
- Nếu chuyển đổi chiếm nhiều thời gian, thử đường đọc Q8 trực tiếp có sẵn trước. Khi cần sửa K10/K11, giải mã ở tile đang dùng, chia sẻ giữa nhiều query head, tích lũy và softmax FP32. [FlashAttention-2](https://arxiv.org/abs/2307.08691) cung cấp cách chia việc, [KIVI](https://arxiv.org/abs/2402.02750) gợi ý kiểm sai số K và V riêng. Không chuyển kết quả trên phần cứng hoặc số bit khác sang MI50.

### Vì sao prefill cần kế hoạch riêng

Muse có 52 block dense. Với M token, cận lạc quan về cường độ tính chỉ tính byte weight Q4_K là 2·M·256/144 = 3,56·M op/B. Ở M=16 đã xấp xỉ 57 op/B nếu đọc weight một lần, so với tỷ số đỉnh INT8/HBM khoảng 53 op/B. Trong thực tế nhiều tile phải nạp lại weight, unpack metadata, hiệu chỉnh min, ghi activation và đồng bộ. Tối đa hóa GB/s GEMV chưa đủ để chọn GEMM. Dùng pp/s, ms/shape và hiệu suất hữu ích khi M tăng để xác định giới hạn.

Với P token mới từ cache rỗng và L=min(P,2048), chi phí QK và AV causal hữu ích trung bình là 4·4096·[39·(L·(L+1)/2+(P−L)·L)+13·P·(P+1)/2]/P. Ước tính 0,22 / 2,02 / 4,76 / 15,26 GOP/token tại 512 / 8K / 32K / 128K, chưa gồm softmax, mask và padding. Ở prompt ngắn ưu tiên GEMM. Với prefix dài, kiểm riêng 13 global và xem 39 local có đọc ngoài cửa sổ không. Chi phí dense khi chỉ tính logits cuối khoảng 50,33 GOP/token cho projections 52 block, cộng 2,69/P GOP/token cho LM head.

[MMQ upstream](https://github.com/ggml-org/llama.cpp/blob/6a72ead8115d17ffe8d37bd32d49cd1135548f96/ggml/src/ggml-cuda/mmq.cu#L534-L563) phân biệt Vega10 và Vega20. [Furnace](https://github.com/sixvolts/llamacpp-gfx906-furnace/blob/6546e4ab6cf7008c043344dcbae5a47a4f4be74e/ggml/src/ggml-cuda/repack-gcn.cu#L2944-L2969) có GEMM Q4_K trực tiếp từ repack, 256 thread, tile chuẩn 64 hàng × 64 token, bước K gồm 4 nhóm 32, microtile 4×4. [Dispatch tile hẹp](https://github.com/sixvolts/llamacpp-gfx906-furnace/blob/6546e4ab6cf7008c043344dcbae5a47a4f4be74e/ggml/src/ggml-cuda/repack-gcn.cu#L5379-L5445) giải thích các biên 32/33, 48/49. Mọi K projection text đều chia hết cho 128, N chia hết cho 64. Tập trung vào đuôi chiều token, tránh padding và chuyển layout lặp. So với dequant + hipBLAS khi stack chạy được đường này, tính cả chi phí chuyển đổi.

## Kiểm chứng bổ sung ngày 21/12/2026

### VERIFIED · Đầu vào thực tế

Đọc lại qua HTTP 206 đúng 13.123.680 byte đầu. Dùng gguf-py 0.19.0 trong khảo sát để đọc bảng mô tả trên file sparse có độ dài danh nghĩa của GGUF. So theo offset khớp cả 731 tên, type, shape, số byte và vị trí trong CSV. Không đọc giá trị tensor từ phần sparse. T03 vẫn phải hash toàn file và sinh chuẩn độc lập. Config [Meta](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/raw/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/config.json) và [Unsloth](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B/tree/a3695f989bc94d62ae63c59293f28e53c0a186de) giống nhau từng byte.

| Tài sản ở revision Unsloth a3695f98 | SHA256 đã tính |
|---|---|
| config.json | `31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e` |
| generation_config.json | `2d4f50d0d337945659503d0f6398e624cb38b7d43f9efb61272dac9851c6cff9` |
| tokenizer.json | `c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d` |
| tokenizer_config.json | `69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f` |
| chat_template.jinja và nội dung tokenizer.chat_template trong GGUF | `ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3` |

**Kiểm thử host đã chạy.** Jinja2 3.1.2 thuần báo unknown tag generation. Dùng [render_jinja_template của Transformers 4.57.3](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/utils/chat_template_utils.py), Jinja2 3.1.6 và tokenizers 0.22.2, không cần torch cho bước này. Một message role user, không system do caller truyền, tools=None, current_date=2026-12-21, reasoning_effort=low, add_generation_prompt=True, bos_token lấy từ tokenizer_config. Encode chuỗi render với add_special_tokens=False. Cả ba có một BOS ở đầu, hai EOT trong prompt và kết thúc bằng 200022,140680. Token điều khiển trong nội dung người dùng được escape. Chỉ xét dừng trên token mới sinh.

| Nội dung chính xác | Số ID | SHA256 của dãy uint32 little-endian nối liền |
|---|---:|---|
| `Xin chào!` | 155 | `dacc5cffc8c6e0211d14f6a2171bee205fcfbc223d70f5d63032513265712331` |
| `print(42)` | 156 | `cb454d809710108acd1efe2805b8c817549448732acb48ada53ec37dab136d6a` |
| `<\|eot\|> <image> <video>` | 163 | `c5b89eeb1863bb54c01d890d001de9971f09eb2571f3bce39907dba535c09ca5` |

### VERIFIED · Biến đổi cần giữ khi rời graph gốc

[Transformers](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py#L300-L345) ghép hai nửa head. [Quy ước chuyển GGUF](https://github.com/ggml-org/llama.cpp/blob/6a72ead8115d17ffe8d37bd32d49cd1135548f96/conversion/muse_glimmer.py#L54-L81) đổi thứ tự hàng Q và K, giữ V. T03 kiểm độc lập bằng vector cơ sở và đẳng thức P·RoPE_half(x) = RoPE_adjacent(P·x), với (Px)[2i]=x[i], (Px)[2i+1]=x[i+64]. Trên GGUF xoay trực tiếp cặp kề nhau. Norm cuối không centered. Bốn norm trong mỗi block đã gộp phần cộng 1. Lấy logit_scale FP32 từ header (0,1961161345243454). Post epsilon 1e−8 lấy từ config vì header chỉ ghi RMS epsilon chung.

Vị trí đến 1.048.575 còn biểu diễn nguyên chính xác bằng FP32 nhưng sai khác làm tròn tần số tăng theo p. Tạo một bảng 64 tần số FP32 đã ghim, nhân p trực tiếp rồi tính sin/cos một lần cho mỗi vị trí mới, dùng lại qua 39 local. Không cộng dồn pha hoặc lưu bảng cho toàn C. Thử cùng tần số ở p=2048,131071,1048575 và kiểm riêng độ lệch so FP64. Chỉ tính sai số kernel so với cùng quy ước làm tròn.

## DERIVED · Chọn việc đáng làm trên Vega20

| Thành phần mỗi token decode | Byte hữu ích | Ở 650 GB/s | Ở 800 GB/s |
|---|---:|---:|---:|
| Gate + Up, 52 block | 7.775.059.968 | 11,96 ms | 9,72 ms |
| Down, 52 block | 3.887.529.984 | 5,98 ms | 4,86 ms |
| QKVG + Wo, 52 block | 2.492.006.400 | 3,83 ms | 3,12 ms |
| LM head | 756.467.712 | 1,16 ms | 0,95 ms |

Tổng ma trận chưa gồm norm và hàng embedding. Với FP16 ở depth 8192 và một lần đọc KV, tất cả byte hữu ích ở 650 GB/s đã cần 23,24 ms. Chỉ còn 1,76 ms trong ngân sách 40 tok/s. 800 GB/s còn 1,12 ms cho 50 tok/s. Đây là kịch bản cùng tốc độ hữu ích, không cộng lại chi phí unpack đã nằm trong timing GEMV. Sau T07 thay bằng tổng thời gian từng shape thực. Nếu riêng 52 lần Gate/Up + Down đã vượt ngân sách, dừng tune sampler và xử lý đường FFN trước.

**Cách chia wave.** Một hàng Q4_K có 16, 26 hoặc 78 block khi K là 4096, 6656 hoặc 19968. Một block 144 B căn 16 B, mỗi cặp nhóm 32 dùng chung 32 B nibble. Đo cách nạp chung rồi tách hai nửa và giữ activation qua cặp Gate/Up. [ISA gfx906](https://releases.llvm.org/14.0.0/docs/AMDGPU/AMDGPUAsmGFX906.html) và [Clang AMDGPU builtins](https://github.com/ROCm/llvm-project/blob/46fcb339fb61119b337f973c7ca9e710a319fdd0/clang/include/clang/Basic/BuiltinsAMDGPU.td) cho phép khảo sát dot4 trước ASM. Nibble không dấu 0..15 mở rộng zero vẫn nằm trong miền INT8 có dấu. Mỗi dot nhóm có trị tuyệt đối ≤60.960, nên INT16 chỉ đủ cho tổng activation. Đo cả bản cộng các tích đã nhân scale trong lane, trừ min đúng một lần mỗi nhóm rồi reduce cuối hàng. Cách này đổi thứ tự FP32, phải kiểm riêng trước khi thay chuẩn.

**Prefill.** 64×64×128 với activation K03 cần 9.216 B cho tile A. Sau unpack W thành INT8 cần thêm 8.192 B và metadata. Hai stage tối thiểu 34.816 B trước metadata, vượt nửa LDS mỗi CU. Bắt đầu một stage. 4.096 accumulator FP32 trên 256 thread cần trung bình 16 thanh ghi mỗi thread chỉ cho tổng. Kiểm VGPR và spill trước tăng tile. K=6656 và 19968 chia hết cho 256. Ưu tiên đuôi M và tái sử dụng metadata qua hai nửa BK=128. LM head chỉ cho hàng được yêu cầu. Ở block 51, K,V vẫn cần cho mọi vị trí, các phép còn lại có thể giới hạn theo hàng đầu ra. Phần dense có thể bỏ tối đa khoảng 0,961/50,327 ≈ 1,91% mỗi hàng bỏ qua. Đo sau khi đã tối ưu 52 FFN, tránh tạo một lịch riêng khi chưa cần.

**Attention.** [GQA](https://arxiv.org/abs/2305.13245) cho phép dùng lại K,V. [Flash-Decoding](https://pytorch.org/blog/flash-decoding/) chỉ ra cần song song hóa theo chiều KV khi số query ít. Với M=1 và g query head/workgroup cùng KV head, S đoạn cho mỗi nhóm tạo 32·S/g workgroup. g=4, S=1 chỉ cấp việc cho tối đa 8/60 CU. Đặt đoạn cố định 2048 cho global ở 8K cũng chỉ có 32 nhóm. Thử g=2,S=4 và g=4,S=8 bên cạnh đường trực tiếp. Cả hai tạo 64 nhóm, chưa đảm bảo occupancy cao. Partial FP32 cần 32·S·(128+2)·4 B cho một query, S=8 là 130 KiB. So tổng thời gian cả merge. Prefill đã có chiều M, không nhân scratch này với toàn bộ prompt.

**Cache.** Với [ring có chỗ cho chunk](ARCHITECTURE.md), Umax=512, C≥2560, số slot trùng bảng ISWA trên do cùng phép tính ở các mốc này. Từ 32K đến 128K, global chiếm 81,0% đến 94,5% dung lượng KV. Chỉ lượng tử global tiết kiệm 780 MiB tại C=131072. Thêm lượng tử 39 local chỉ tiết kiệm tiếp 45,70 MiB, bất kể tăng C. Đo lần lượt FP16, Q8 global và Q8 toàn bộ với chung một đường đọc tile. Chỉ giữ biến thể có lợi rõ ràng. Không gán kết quả QAD INT4 của Meta cho cache này.

<a id="cpu-w4a8"></a>

## MEASURED · Thử W4A8 trên CPU với hai ma trận thật

**Kết luận hẹp.** Giữ activation INT8 nhóm 32 cho thử nghiệm đầu. Trên tám đầu vào của block 0, dùng một scale cho cả token làm sai số tăng 4,46 lần ở K và 4,89 lần ở V. Đây là phép thử trên UD, chưa kiểm FFN, logit, perplexity, chất lượng hội thoại hay tốc độ GPU. Biến thể một scale chỉ thay kích thước nhóm để đối chiếu, không tái hiện checkpoint QAD của Meta.

Đọc từng vùng HTTP 206 của [GGUF đã ghim](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/ed6648bec6218743a833b54606b4ab8a6fce0d87/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf) theo offset tuyệt đối trong CSV. SHA256 của các byte nối theo thứ tự sau là `8eca12a3ce2401eca006fd84fb8e8368838a400a78489ba3aac581ff844e0b07`.

1. Toàn bộ attn_norm, attn_k, attn_v, attn_q_norm và attn_k_norm của block 0 theo thứ tự này. Kiểm cả 128 hệ số Q bằng float32(3,87) và K bằng 1.
2. Tám hàng token_embd.weight theo thứ tự ID 200000, 158616, 124927, 13, 1787, 3763, 140680, 200008. Mỗi hàng 3744 B tại 769591392 + 3744·ID.

Dùng NumPy 1.26.4, một luồng OpenBLAS. Giải mã embedding, RMS không scale rồi RMS với attn_norm, cùng epsilon 1e−5. So từng Y=X·Wᵀ kích thước 8×256 trước QK norm và cache. Mốc A dùng activation và weight đã giải mã FP32. B thay đổi độ chính xác như bảng, vẫn nhân và tích lũy FP32. Đo ‖B−A‖F/‖A‖F trên toàn ma trận.

| Đầu vào cho phép nhân | K | V |
|---|---:|---:|
| FP16 cho X và W đã giải mã | 0,00694% | 0,01578% |
| INT8 nhóm 32 cho X, dx FP16 theo K03 | 0,17171% | 0,39341% |
| INT8 nhóm 6656 cho X, cùng quy tắc scale | 0,76560% | 1,92529% |

Đối chiếu riêng giải mã hai ma trận bằng công thức K02 với gguf-py 0.19.0 trong khảo sát, khớp từng giá trị. Tính dot INT32 và hiệu chỉnh min nhóm 32 theo K04. So với nhân FP32 trên cùng activation đã lượng tử rồi giải mã, sai khác tuyệt đối lớn nhất ở K là 4,01×10⁻⁵ và V là 1,29×10⁻⁵. Cả hai qua atol=rtol=10⁻⁴. T03 cần tái tạo độc lập từ GGUF đầy đủ, không phụ thuộc gguf-py hay kết quả có sẵn.

<a id="layout-ffn"></a>

## DERIVED · Layout FFN trên Wave64

Từ [CSV](../muse-glimmer-ud-q4_k_xl-tensors.csv), 156 ma trận FFN có 80.990.208 block Q4_K. Chi phí dưới đây chỉ thay FFN, chưa tính padding. Cột cuối là kịch bản một lần đọc mỗi byte layout đã chọn và KV FP16 tại 8192 token với 1 TB/s, tính theo 10¹² / (14.916.685.472 + 190.840.832 + (B−144)·80.990.208). Đây là giới hạn lạc quan cho kịch bản đó.

| B/block | Biểu diễn | FFN GiB | Tăng GiB | tok/s decode lý tưởng |
|---:|---|---:|---:|---:|
| 144 | Gốc hoặc tách payload khỏi metadata | 10,862 | 0 | 66,19 |
| 148 | 128 B mã + 16 B scale/min + 4 B d/dmin | 11,163 | 0,302 | 64,80 |
| 160 | 128 B mã + 16 hệ số FP16 | 12,068 | 1,207 | 60,96 |
| 192 | 128 B mã + 16 hệ số FP32 | 14,482 | 3,621 | 52,65 |
| 272 | 256 B mã mở rộng INT8 + 16 B metadata gốc | 20,516 | 9,655 | 39,26 |
| 276 | 256 B mã mở rộng INT8 + 20 B metadata | 20,818 | 9,956 | 38,76 |

148 B thêm 308,95 MiB. Nếu decode bị giới hạn bởi đọc FFN thì cần tăng tốc độ đọc byte thực hơn 2,78% để bù phần tăng dung lượng của riêng FFN, hoặc tiết kiệm đủ thời gian giải mã. Với 272/276 B, riêng ngân sách byte đã vượt 25 ms. Vì vậy thử bung mã trong tile GEMM rồi dùng lại giữa nhiều token. [Furnace](https://github.com/sixvolts/llamacpp-gfx906-furnace/blob/6546e4ab6cf7008c043344dcbae5a47a4f4be74e/README.md) là đối chứng về tách vùng. Đo độc lập theo [hướng dẫn HIP về truy cập bộ nhớ, LDS và thanh ghi](https://rocm.docs.amd.com/projects/HIP/en/latest/understand/performance_optimization.html). Không suy một lệnh đọc của wave sẽ tương ứng một giao dịch HBM.

**Kiểm tra host đã chạy.** NumPy default_rng(906), lần lượt K=6656 và 19968. Sinh 64 hàng byte ngẫu nhiên uint8 theo [64,K/256,144], giữ bốn byte half như dữ liệu thô. Đóng gói ba vùng theo K06 rồi đảo lại khớp toàn bộ. Với activation int32 ngẫu nhiên trong [−127,127] dùng chung cho các hàng, so 13.312 và 39.936 tổng dot nguyên nhóm 32 với cách đọc trực tiếp. Tất cả khớp. Đây là kiểm ánh xạ byte và dot của cặp hàng trên dữ liệu tổng hợp.

**Đối chiếu thêm bằng trọng số thật, CPU.** Đã đọc lại qua HTTP 206 và kiểm hash header cùng 731 mô tả tensor. Lấy hàng 0 của Gate và Up, hàng 0–1 của Down ở block 0, tổng 29.952 B. SHA256 ghép ba vùng theo thứ tự trên là `ef78adf09a95794f3e05ada8f32a916106e97e3b6716b8366754e79bf08a207a`. Repack 148 B rồi đảo lại khớp từng byte. Với mỗi K, khởi tạo lại NumPy default_rng(906), lấy mã int32 trong [−127,127] theo [K/256,1,8,32], dx=1. So tổng tích đã hiệu chỉnh min với giải mã rồi nhân ở FP64, khớp 416 nhóm Gate/Up và 1.248 nhóm Down. Chưa xác nhận làm tròn FP32 trên GPU, activation thật qua K03 hay tốc độ. T08 vẫn cần kiểm trên card.

<a id="pp512"></a>

### Ngân sách prefill từ cache rỗng

52 block cần 50,327 GOP projection/token, riêng FFN là 41,467 GOP (82,4%). Tính hai phép cho một nhân cộng. LM head một hàng, softmax, QK/AV, chuyển kiểu và điều phối tính riêng. Với pp512, lấy 512 chia tốc độ mục tiêu rồi chia cho 52 để có ngân sách bình quân mỗi block. Thời gian ngoài block cũng phải nằm trong tổng này.

| Mục tiêu pp512 | Tổng giây | ms/block tối đa bình quân | TOP/s projection hữu ích | % của 53 TOP/s |
|---:|---:|---:|---:|---:|
| 300 | 1,707 | 32,82 | 15,10 | 28,5% |
| 400 | 1,280 | 24,62 | 20,13 | 38,0% |
| 500 | 1,024 | 19,69 | 25,16 | 47,5% |
| 600 | 0,853 | 16,41 | 30,20 | 57,0% |

Đỉnh [INT8 của AMD](https://www.amd.com/en/products/specifications/accelerators.html) áp dụng cho số học thuận lợi. Tỷ lệ trên chỉ quy đổi khối lượng hữu ích, chưa đo hiệu suất lệnh. Nếu riêng Gate/Up và Down trung bình đã mất 20 ms mỗi block ở M=512, mốc 500 tok/s không thể đạt với lịch này. Nếu nhanh hơn, vẫn phải trừ thời gian các phần còn lại.

### HYPOTHESIS · Tối ưu tiếp theo

1. **Activation K03.** Record 36 B làm địa chỉ mã nhóm kế tiếp lệch 4 B theo modulo 16. Thử tách vùng 32 B mã và 4 B (dx, tổng nguyên) giữ nguyên số byte. Đo từ lúc tạo activation đến hết các projection cùng input. Loại nếu chi phí ghi hoặc truy cập metadata xóa lợi ích.
2. **SwiGLU và K03 cho Down.** Theo ý tưởng [SiLU, nhân và lượng tử theo nhóm của vLLM](https://docs.vllm.ai/en/v0.35.0/api/vllm/kernels/helion/ops/silu_and_mul_per_block_quant/), thử một kernel nhận hai đầu ra Gate/Up, tạo thẳng K03. Ở pp512, tránh một lượt ghi và đọc Z FP32 là 2·512·19968·4·52 = 4056 MiB lưu lượng logic nếu mốc gốc materialize Z. Con số này không phải VRAM tiết kiệm hay số byte HBM đo được. Đo sau khi đã tách riêng lợi ích layout.
3. **Đuôi prompt và append ngắn.** Thử giữ weight qua 2/4/8 cột cho FFN, đo đối chiếu GEMV lặp và GEMM tiled tại M nhỏ. Chỉ thêm nhánh nếu tác động rõ lên prompt thật. Không lấy ngưỡng dispatch của engine khác.

## HYPOTHESIS · Giảm thời gian chờ mà giữ nguyên độ chính xác

Quyết định [ADR 0002](adr/0002-q4k-w4a8.md) loại activation 4 bit khỏi cả nghiên cứu và phát hành. Mẫu K/V block 0 chỉ so hai kích thước nhóm INT8 với mốc FP32. Mẫu đó chưa đo độ nhạy của toàn model. Giữ riêng bằng chứng số học và quyết định không hạ precision.

| Hướng | Cơ sở | Dấu hiệu đáng thử trên MI50 |
|---|---|---|
| Lập lịch lệnh trong GEMV/GEMM | [LLVM gfx9 waitcnt](https://releases.llvm.org/18.1.0/docs/AMDGPU/gfx9_waitcnt.html) phân biệt các bộ đếm cho bộ nhớ vector và LDS. [HIP về occupancy](https://rocm.docs.amd.com/projects/HIP/en/latest/understand/performance_optimization.html) giải thích đánh đổi giữa thanh ghi và số wave thường trú. | Disassembly cho thấy chuỗi load, chờ rồi mới tính, trong khi còn dot độc lập. Thử nạp trước một bước K và xen dot4 với giải mã metadata. Chỉ kết luận khi thời gian giảm. |
| Persistent GEMM | [TorchInductor](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/kernel/mm.py) có mẫu persistent không cần TMA cho AMD. [HIP cooperative groups](https://rocm.docs.amd.com/projects/HIP/en/develop/reference/hip_runtime_api/modules/cooperative_groups_reference.html) mô tả đồng bộ cấp grid. | Tách chi phí phân phối tile trong GEMM khỏi khoảng trống CPU giữa các launch. Không giả định mọi workgroup cùng thường trú trên 60 CU. |
| Prefix cache | [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) tái sử dụng KV của phần đầu trùng nhau. | Lượt hỏi mới giữ nguyên tài liệu hoặc mã nguồn đầu prompt nhưng thay câu hỏi cuối. Với một sequence, thử một mốc phục hồi trước khi cân nhắc cache nhiều nhánh. Lợi ích cần đo ở TTFT, không quy thành tốc độ decode. |

Các nguồn trên là cơ sở thiết kế. Khả năng chạy cooperative launch và hiệu quả của từng phương án trên gfx906 vẫn cần kiểm ở máy đích.
