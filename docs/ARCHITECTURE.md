# MI-Kernel độc lập cho MI50 × Muse-Glimmer 1.5

**Phạm vi** — Linux, một MI50 32 GiB gfx906 Wave64, một sequence text, một [GGUF UD-Q4_K_XL đã ghim](RESEARCH.md). Engine sở hữu toàn bộ forward pass. C++ và HIP cho core, không có registry model, backend đa GPU, graph tổng quát, fallback CPU hay nhánh tương thích llama.cpp. Đây là kiến trúc đích. [Bản thử nghiệm](BUILD.md) đã cross-compile, còn chờ kiểm chứng trên thiết bị.

```mermaid
flowchart TD
    File[GGUF đã kiểm tra] --> Loader[Chỉ mục 731 tensor và upload]
    Loader --> W[Weights cố định trên MI50]
    CLI[Text CLI và tokenizer cục bộ] --> IDs[Token IDs]
    IDs --> Run[MI-Kernel · 13 nhóm mỗi nhóm 3 local và 1 global]
    W --> Run
    Run --> PP[Prefill GEMM]
    Run --> TG[Decode GEMV]
    PP --> Attn[GQA online và FFN]
    TG --> Attn
    Attn <--> KV[39 ring và 13 global]
    Attn --> Head[Norm cuối và LM head]
    Head --> Sample[Softcap và greedy]
    Sample --> IDs
```

## Ranh giới build và sử dụng

- Core build với CMake, HIP/LLVM chỉ nhắm gfx906, thư viện chuẩn và API hệ thống. Dùng thư viện hệ thống cho SHA256 khi kiểm file. Không cần hipBLAS, rocBLAS, PyTorch, GGML, llama.cpp hay Furnace để build/chạy core. Không nhúng source, link tĩnh/động, tải plugin hay gọi CLI của các engine này. Các thuật toán và định dạng công khai là tài liệu đối chiếu. Ghi nguồn và giấy phép nếu tái sử dụng thành phần ngoài.
- Core nhận ID nguyên trong [0,202048), kiểm chiều dài và sức chứa trước launch. Tạo context, prefill chuỗi ID, decode từng ID, reset và giải phóng. Trả ID greedy hoặc hàng logits theo yêu cầu kiểm thử. Không đưa kiểu dữ liệu của công cụ ngoài vào ABI. Cùng đường chạy cho CLI và benchmark native.
- CLI text là lớp riêng. Dùng [Hugging Face Tokenizers](https://huggingface.co/docs/tokenizers/main/en/api/tokenizer) và [chat template](https://huggingface.co/docs/transformers/en/chat_templating) với [tokenizer.json, tokenizer_config.json và chat_template.jinja](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B/tree/a3695f989bc94d62ae63c59293f28e53c0a186de) lưu cục bộ, ghim hash và phiên bản thư viện. [LFS của tokenizer.json](https://huggingface.co/api/models/unsloth/Muse-Glimmer-1.5-30B/tree/a3695f989bc94d62ae63c59293f28e53c0a186de) công bố SHA256 `c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d`. Chạy offline, không tải weights BF16 hay mã model từ xa. Dùng trình render Transformers có hỗ trợ thẻ generation, sau đó encode với add_special_tokens=False. Kiểm [ba mẫu ID đã đo](RESEARCH.md), BOS duy nhất, EOT trong prompt và round-trip tiếng Việt/code. Giữ đường nhập ID hoạt động khi thiếu frontend, báo lỗi rõ nếu gọi text.
- T01 dùng binary ngoài ở môi trường riêng để tạo bảng so sánh nếu có. Cả fixture, build, test bắt buộc và đóng gói phải chạy được khi không có các binary đó.

## Loader chuyên biệt

1. Kiểm đúng MI50 32 GiB bằng nhận diện thiết bị, PCI/subsystem và topology, target, Wave64, 60 CU và dung lượng khả dụng. gfx906 cũng có trên card khác. Ghi nhận diện không rõ và từ chối thiết bị ngoài phạm vi trước upload.
2. Sinh bảng cố định lúc build từ [CSV](../muse-glimmer-ud-q4_k_xl-tensors.csv) đã kiểm với header. Ghim SHA256 CSV gốc `4aec83ccfcff779c01462e304e2f42b9c8140aab0d7058d6bb5c76ab9da66f1e` và bảo toàn byte xuống dòng khi đóng gói. Kiểm 731 tên duy nhất, 418 Q4_K và 313 F32, shape từng vai trò, K chia hết 256 cho Q4_K, offset tuyệt đối và số byte bằng phép toán 64 bit có kiểm tràn. Từ chối khoảng chồng, thiếu và thừa. Không cần parser GGUF tổng quát. Cache ngoại tuyến T25 chỉ xét sau T22.
3. Mở file chỉ đọc, xác nhận 15.686.273.120 byte, magic, v3, số tensor, SHA256 header và toàn file theo [revision](RESEARCH.md). Dùng cùng file descriptor cho kiểm tra và nạp, tránh mở lại theo tên. Ghi chi phí xác minh riêng và tính vào cold start. Sai hash hoặc metadata thì dừng. Đổi revision cần xét lại bảng và fixture.
4. Nạp từng phần qua staging có giới hạn. Embedding, 52 block, output và cache đều trên GPU. Dùng [layout theo vai trò](adr/0006-wave64-layout.md) được chọn từ T07 và T20a. Nếu chuyển Gate/Up, lấy các hàng tương ứng từ hai offset GGUF bằng cùng descriptor đã kiểm. Ghi thẳng vào đúng vùng đích hoặc ghép từng tile trong staging. Tính riêng kích thước GGUF và kích thước device. Kiểm mọi consumer kể cả phần dư prefill. Không giữ bản sao đầy đủ hay ghi ngược GGUF.

## Lịch tính cố định

Theo đúng [công thức Muse](RESEARCH.md). Một HIP stream, hai residual luân phiên, scratch tái sử dụng theo thời gian sống. Gán layer 4g+3 là global ngay lúc tạo lịch. Khi nạp, cố định layout cho từng phép chiếu theo K06. Bộ QKVG có thể dùng chung activation dù bốn tensor riêng. Dùng năm nhóm shape trong [benchmark](BENCHMARK.md) với các projection con trỏ riêng. Q, K, V, gate và Gate/Up không mặc nhiên liên tiếp trong file. Giữ hai epsilon, scale Q/K đã gộp, RoPE chỉ local, sigmoid trước Wo, SiLU và softcap đúng thứ tự.

- **M=1** dùng GEMV Q4_K × INT8 dot4 sau khi qua kiểm sai số. Có thể chạy tuần tự để làm chuẩn cho prompt ngắn. **M>1** dùng GEMM tiled cho prefill, thử tile 64×64×128 với 256 thread. Xử lý đuôi theo M thật, không thêm token giả. Tái dùng activation đã lượng tử khi input, scale và layout trùng. Một quy tắc hiệu chỉnh min cho cả hai đường theo [K04](KERNEL_SPEC.md). Khi tất cả projection chạy W4A8, mỗi block chỉ cần bốn lần chuẩn bị activation K03 cho QKVG, Wo, Gate/Up và Down, cộng một lần sau norm cuối cho LM head. Không tạo ma trận trọng số FP16 thường trú. Đường W4A16 dot2 chỉ mở cho shape cần điều tra nếu W4A8 làm giảm chất lượng.
- K10, K11 và K18 dùng chung phép tích lũy attention online FP32. Local và global khác khoảng vị trí hợp lệ và ánh xạ slot. Với M=1 đo cả nhóm nhỏ và chia đoạn theo [số workgroup](RESEARCH.md). Với nhiều query ưu tiên song song theo M. Tile K+V FP16 dài 64 cho một KV head tốn 32 KiB, hai tile dùng hết LDS trước scratch. Chỉ giữ logits cuối khi sinh thường. LM head, scale, softcap, argmax trên GPU. Dừng EOS 200001 hoặc EOT 200008. Chế độ kiểm thử có thể yêu cầu logits nhiều hàng.
- Giữ bảng sin/cos của tối đa Umax vị trí cho một chunk, dùng lại qua mọi local. Không cấp phát trong vòng decode. Eager trước, HIP Graph chỉ sau khi đo chi phí launch. Hủy capture khi đổi địa chỉ, layout hoặc grid. Lỗi sau khi có thể đã ghi KV làm mất hiệu lực toàn request. Reset trước khi dùng lại, hủy context nếu lỗi HIP không phục hồi.

## Cache và ngân sách VRAM

C là sức chứa tổng, tối đa 1.048.576. Chọn Umax lúc tạo context, mặc định min(C,512), cố định suốt phiên. Mỗi chunk có 1 ≤ M ≤ Umax và p+M ≤ C với p là số token đã commit. Kiểm trước khi ghi. Tách K và V theo [KV head, slot, 128], chiều cuối liên tục hoặc bốn block Q8_0.

### Ghi một lần cho cả decode và prefill

- 13 global ghi thẳng vào C slot. 39 local có cửa sổ logic W=2048 và **R=min(C,W+Umax)** slot vật lý. Với local, ghi K,V mới của layer cho toàn chunk vào t mod R trước attention trên cùng stream. Với query i, local chỉ đọc [max(0,i−W+1),i], global [0,i]. Tách local thành tối đa hai dải liên tục tại biên R. Không áp dụng bitmask 2047. RoPE và mask luôn dùng vị trí tuyệt đối.
- Chứng minh an toàn với p token cũ và M token mới. Hợp các key cần đọc nằm trong [max(0,p−W+1),p+M−1], dài tối đa min(C,W−1+M) ≤ R. Ánh xạ modulo đơn ánh trên khoảng này. Không cần staging hay kernel copy để commit. Với Umax=512, chi phí tăng 19,5 MiB FP16 cho cả 39 local so với ring 2048 slot. Thiết kế này cũng giữ được W vị trí trước chunk nếu cần bỏ suffix tại T23.
- Chỉ commit độ dài sau khi cả 52 layer và phần đầu ra yêu cầu hoàn tất, không có lỗi HIP hay lỗi số học. Kiểm cờ lỗi device tại điểm đồng bộ trả kết quả, không đồng bộ host theo từng nhóm 32. Lỗi sau ghi có thể phá phiên, buộc reset. ID vừa được chọn chưa có KV cho tới khi forward chính ID đó. ID đầu lấy từ prefill. Với prompt P>0, giới hạn phiên ở P+N≤C cho N ID sinh theo ngân sách đã đặt, dù ID cuối chưa cần forward. Khi nối lượt, so khớp toàn bộ prefix đã commit, kể cả template và cấu hình. Mặc định khi đầu vào thay đổi phần đã commit, reset rồi prefill lại. Không tự lùi ring. Giữ logits cuối hoặc kết quả greedy để xử lý hit toàn prefix mà không forward trùng.

<a id="prefix"></a>

### Một mốc phục hồi prefix trong phiên · T27 tùy chọn

Với prefix dài P token đã commit, giữ nguyên vùng [0,P) của 13 global. Các nhánh chỉ ghi từ P trở đi. Chụp riêng các vị trí [max(0,P−2048),P) của 39 local theo thứ tự tuyệt đối cùng cấu hình, ID và logits cuối hoặc kết quả greedy. Dung lượng KV tăng 39·min(P,2048)·b_local, tối đa 78 MiB FP16 hoặc 41,4375 MiB Q8_0. Cộng riêng chi phí ID, logits và metadata.

1. Ưu tiên nối tiếp lịch sử hiện tại nếu khớp toàn bộ. Nếu rẽ nhánh, chỉ phục hồi khi cùng phiên, cùng model, template, cấu hình tính toán, layout KV, R và khớp chính xác P ID đầu sau render. Nếu ngắn hơn P hoặc chỉ trùng một phần, xử lý như cache miss.
2. Chờ các phép ghi hoàn tất, khôi phục từng slot local t mod R và kết quả cuối tại P. Vô hiệu suffix global cũ qua độ dài hợp lệ và mask. Chỉ công bố lại P khi khôi phục thành công. Forward đúng phần mới, trả kết quả đã lưu nếu suffix rỗng.
3. Reset phiên, thay cấu hình, lỗi sau ghi hoặc lỗi phục hồi làm mất hiệu lực mốc. Không chia sẻ KV giữa phiên, không lưu cache này ra đĩa. Khi không có mốc hợp lệ, dùng prefill từ đầu trên context hợp lệ.

### Precision và giới hạn

- P1 dùng FP16. QG dùng Q8_0 cho 13 global, giữ 39 local FP16. Q dùng Q8_0 toàn bộ. T21 so từng bước trên cùng kernel theo dtype của layer, không tạo bộ chuyển đổi cache giữa phiên. Lượng tử K sau norm và RoPE nếu có, V sau projection. Attention đọc đúng byte vừa ghi, giải mã trong tile. Không dùng Hadamard.
- KV thường trú = 39·R·b_local + 13·C·b_global, b=1024 B cho FP16 hoặc 544 B cho Q8_0. C=131072 và Umax=512 cho P1/QG/Q lần lượt 1,720 / 0,958 / 0,914 GiB. Cộng payload gốc 15.673.149.440 B, chênh lệch layout từng tensor, alignment, partial softmax, residual, activation, logits, staging loader và runtime theo peak thực. Đo cấp phát riêng với traffic đọc hữu ích vì local chỉ đọc tối đa W.
- Nếu thiếu bộ nhớ khi tạo context, giảm Umax theo lũy thừa hai đến 1, tính lại R và toàn bộ scratch rồi báo số byte thiếu nếu vẫn thất bại. Giữ nguyên C và dtype. Ghi Umax thực, không coi hai lượt khác Umax là A/B cùng cấu hình.

## Quyết định

[HIP](adr/0001-hip-gfx906.md) · [Q4_K](adr/0002-q4k-w4a8.md) · [Độc lập](adr/0003-standalone.md) · [KV](adr/0004-hybrid-kv-cache.md) · [Lịch](adr/0005-static-execution.md) · [Layout Wave64](adr/0006-wave64-layout.md)
