# Kiến trúc MI50 Native W4A8

## Phần đã có trong repo

| Mã nguồn | Phạm vi đã triển khai |
|---|---|
| [quant.py](../tools/quant.py) | `interleave` đổi thứ tự nibble. `activation` trả mã INT8 và scale FP16 theo token. `project` tính tổng nhóm nội bộ, trả ma trận FP32 [M,N]. Chưa có đường cast BF16 tham chiếu |
| [check_meta.py](../tools/check_meta.py) | Đọc header ba shard và mẫu 64 hàng gate lớp 0 qua HTTP Range. Đảo layout mẫu và đối chiếu phép chiếu với FP64 dùng chung A8 |
| [plan.hpp](../src/plan.hpp) và [attention.hpp](../src/attention.hpp) | Kiểm giới hạn context, tính số slot, khoảng chỉ số ring và phân đoạn global. Chưa cấp phát KV hoặc tính softmax |
| [generation.hpp](../src/generation.hpp) | `extends` so tiền tố ID. `generate` gọi callback để lấy token, dừng ở 200001, 200008 hoặc giới hạn sinh. [Test host](../tests/host.cpp) dùng callback giả |
| [device.hpp](../src/device.hpp) và [probe.hip.cpp](../src/probe.hip.cpp) | Xác minh thiết bị, kiểm phép cộng, dot4, dot2 và đo launch, copy, đọc HBM khi có card |
| [score.py](../tools/score.py) | So hai bộ logits đã có cùng chuỗi ID. [Test](../tests/test_score.py) dùng fixture tổng hợp |

Các mục dưới đây mô tả hợp đồng của model và thiết kế đích. Xem [checklist](tickets/README.md) để phân biệt phần đã kiểm trên host, phần đã cross-compile và phần cần chạy trên GPU.

## Nguồn và phạm vi

Chỉ dùng hai checkpoint QAT của Meta. Converter chỉ đổi cách lưu, không tìm lại lưới, scale hay offset. Lượng tử activation và KV trong lúc suy luận theo recipe của target là thao tác riêng.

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
- **A8.** Mỗi token có một `sx = fp16(max(amax / 127, 2^-24))` trên toàn K. Làm tròn `x / sx` đến số nguyên gần nhất, hòa chọn số chẵn, chặn trong [-127,127]. Tính tổng mã INT32 riêng từng nhóm 256. Kernel dự kiến dùng lại tổng giữa các hàng trọng số.
- **Projection.** [Chuẩn CPU](../tools/quant.py) tính `sx * Σg scale[g] * (dot_i32[g] + offset[g] * sum_i32[g])` với tích lũy ngoài nhóm FP32. So kernel với chuẩn này. Đánh giá riêng độ lệch so với graph có cast BF16. Embedding chỉ giải mã hàng được chọn.

## Layout và kernel dự kiến

Converter ngoại tuyến dự kiến tạo `glimmer-target.mi50`. Mỗi 256 weight dùng 128 byte mã và 4 byte metadata. Layout tham chiếu tách mảng mã và mảng cặp FP16 (scale, offset). Trong mỗi từ 32 bit, byte i chứa `q[i] | (q[i+4] << 4)` với i từ 0 đến 3. Hai phép tách nibble tạo hai toán hạng cho dot4. Thử gộp theo hàng Q/K/V/gate và gate/up FFN, giữ đúng thứ tự hàng của metadata.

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

Thử layout riêng cho GEMV (M=1), small-M (2–16), GEMM prefill (M>16), embedding và LM head. Đây là phân vùng khởi đầu. Đo cả hai phía của mỗi ngưỡng. Embedding cần truy cập một hàng, LM head thường quét toàn vocab. Mỗi tensor có mã layout và quy tắc đảo hoán vị. Chỉ giữ thêm bản sao cho ma trận có lợi ích toàn bước sau khi tính chi phí nạp, VRAM, KV và scratch ở context mục tiêu.

### Reduction và fusion FFN

So hai kernel trên cùng mã A8. Gọi D[g,l] là dot INT32 cục bộ của lane l trong nhóm g và S[g] là tổng A8 của cả nhóm.

- **Theo nhóm** — cộng D[g,l] bằng INT32 trước khi áp scale và offset như chuẩn CPU.
- **Cuối hàng** — mỗi lane tích lũy FP32 `scale[g] * D[g,l]`. Đúng một lane phụ trách mỗi nhóm cộng thêm `scale[g] * offset[g] * S[g]`. Cộng các lane của hàng rồi nhân sx. Kiểm cả nhóm chia qua nhiều vòng lặp. Đối chiếu dot cục bộ, sai số FP32 và thời gian, đặc biệt ở K=19968.

Giữ đường FFN tách kernel làm chuẩn. Thử lần lượt năm bước sau, đo từng lần gộp.

1. Gộp RMSNorm, lượng tử A8 và tổng nhóm sau khi đã có thống kê toàn hàng.
2. Ghép hàng gate/up, tính SwiGLU ngay khi có cả hai kết quả, lưu z và amax cục bộ.
3. Gộp amax trên đủ 19968 phần tử mỗi token rồi lượng tử z và tính tổng nhóm cho down.
4. Tính down và tổng bình phương cục bộ.
5. Gộp tổng bình phương, post-norm rồi cộng residual. Kiểm trace trước và sau từng điểm gộp.

### Autotuner gfx906

Sinh tổ hợp hợp lệ theo tài nguyên và shape. Đo từng nhóm tham số trước khi phối hợp các cấu hình tốt.

| Tham số | Ứng viên ban đầu |
|---|---|
| Lane/hàng và hàng/wave | 8, 16, 32, 64 lane tương ứng 8, 4, 2, 1 hàng khi chia đều Wave64 |
| Workgroup và vector load | 64, 128, 256 thread · 64 hoặc 128 bit nếu đủ căn chỉnh |
| Vòng K | Unroll 1, 2, 4 · prefetch trước 0, 1, 2 tile |
| Dữ liệu | A8 qua cache hoặc LDS · metadata tách hoặc xen kẽ · hai cách reduction |
| Tile GEMM (M × N) | 32×64, 64×64, 64×128 |

Loại cấu hình vượt LDS, sai căn chỉnh, sai shape hoặc sai kết quả trước khi xếp hạng. Ghi VGPR, SGPR, scratch và spill. So thời gian cả bước có A8 và chi phí chuyển layout. Giới hạn số specialization theo lợi ích đo được và kích thước binary.

Profile dự kiến ở `profiles/gfx906/muse-glimmer-1.5-30b.json`. Khóa theo thiết bị, ROCm, compiler và flags, phiên bản kernel, revision model, layout, phép toán, M/N/K và dtype. Lưu mã kernel thắng, tham số, sai số và số đo lặp. Nếu profile thiếu, cũ hoặc không khớp layout đã nạp, chạy kernel tham chiếu tương thích. Kiểm lại khi đổi toolchain.

## Graph target dự kiến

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

## Thiết kế drafter W4A16 tùy chọn

[meta-models/Muse-Glimmer-1.5-30B-INT4-assistant tại 1966a87](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/blob/1966a87abdb368b106ae19d1382667ecf6d0b928/packed_quant_config.json) có 36 ma trận W4, 45 tensor BF16, activation và KV BF16. Đóng gói riêng. [Config DFlash-2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/blob/1966a87abdb368b106ae19d1382667ecf6d0b928/config.json) dùng block 16, tap 1/13/25/37/49 và selector top-16. Trường target của assistant chỉ định đúng checkpoint trên. Giữ activation và KV BF16, không áp A8 của target cho assistant. Đo block 8 riêng sau khi xác minh block 16. Giữ đường autoregressive độc lập.
