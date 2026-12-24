# Kiến trúc MI50 Native W4A8

## Nguồn và phạm vi

Dùng [Meta INT4 tại a40eef9](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf). Shard 1–3 chứa phần text. Bỏ shard 4 chứa vision. [Cấu hình](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/a40eef960bfbb0afd41ced4ba1fc168f46d968bf/config.json), [layout](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/a40eef960bfbb0afd41ced4ba1fc168f46d968bf/packed_quant_config.json) và [recipe QAT](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/a40eef960bfbb0afd41ced4ba1fc168f46d968bf/qat_quantization_spec.json) là chuẩn đối chiếu. Dùng tokenizer và template cùng revision.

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
- **A8.** Mỗi token có một `sx = fp16(max(amax / 127, 2^-24))` trên toàn K. Làm tròn `x / sx` đến số nguyên gần nhất, hòa chọn số chẵn, chặn trong [-127,127]. Tính tổng mã INT32 riêng từng nhóm 256 và dùng lại giữa các hàng.
- **Projection.** [Chuẩn CPU](../tools/quant.py) tính `sx * Σg scale[g] * (dot_i32[g] + offset[g] * sum_i32[g])` với tích lũy ngoài nhóm FP32. So kernel với chuẩn này. Đánh giá riêng độ lệch so với graph có cast BF16. Embedding chỉ giải mã hàng được chọn.

## Layout và kernel dự kiến

Converter ngoại tuyến tạo `glimmer-target.mi50`. Mỗi 256 weight dùng 128 byte mã và 4 byte metadata. Tách mảng mã và mảng cặp FP16 (scale, offset). Trong mỗi từ 32 bit, byte i chứa `q[i] | (q[i+4] << 4)` với i từ 0 đến 3. Hai phép tách nibble tạo hai toán hạng cho dot4. Thử gộp theo hàng Q/K/V/gate và gate/up FFN, giữ đúng thứ tự hàng của metadata.

Định dạng trên đĩa phải có version, revision nguồn, checksum, shape, dtype, offset và chiều dài từng vùng. Ghi little-endian với offset tường minh, không ghi trực tiếp struct C++. Thử căn vùng dữ liệu 4096 byte và tensor 256 byte. Chốt layout sau benchmark, cho phép loader từ chối version không tương thích.

[MI50](https://rocm.docs.amd.com/en/docs-7.2.3/reference/gpu-arch-specs.html) có 60 CU, Wave64 và 64 KiB LDS/CU. Dùng C++20/HIP, tích vô hướng bằng `v_dot4_i32_i8`. Thử 8 lane × 32 weight và 32 lane × 8 weight mỗi nhóm. Hiệu chỉnh offset đúng một lần cho mỗi nhóm trước khi cộng các nhóm khác scale. Reduction nhiều wave cần đồng bộ qua LDS. Đo riêng GEMV, small-M và GEMM prefill, gồm cả chi phí A8.

## Graph target dự kiến

1. Tra embedding, chuẩn hóa rồi vào 52 block. Xử lý hệ số RMSNorm centered đúng một lần. Epsilon thường 1e-5, post-norm 1e-8.
2. Sau input norm, lượng tử A8 chung cho Q/K/V/gate. GQA 32 Q và 2 KV head, mỗi head 128 chiều. Chuẩn hóa Q/K theo head, áp hệ số Q 3,87 đúng một lần. Giữ thứ tự half-split của Meta.
3. Block đánh số từ 0. Block có `i % 4 == 3` dùng global NoPE. 39 block còn lại dùng RoPE theta 500000 và cửa sổ 2048. Nhân kết quả attention với sigmoid(gate) trước A8 và O. Post-norm rồi cộng residual.
4. Pre-FFN norm → A8 → gate/up → SwiGLU → A8 → down → post-norm → residual. Sau block cuối, final norm → A8 → lm_head, áp output multiplier 0,19611613513818404 và softcap 20. Kiểm tra từng điểm với graph tham chiếu trước khi fuse.

## KV và ngữ cảnh

Chuẩn Meta dùng BF16 cho SWA và fractional Q4 nhóm 32 cho global, K sau QK norm và V sau projection. Trên MI50 đo FP16 toàn bộ trước, sau đó thay riêng global bằng Q4. Kiểm chứng sai lệch khi thay BF16 bằng FP16.

[Plan](../src/plan.hpp) cấp SWA `min(capacity, 2048 + chunk)` slot mỗi lớp để ghi trước chunk mà vẫn giữ lịch sử. [Key ranges](../src/attention.hpp) tách tối đa hai vùng khi vòng đệm quay đầu. Global giữ toàn bộ prefix. Tại 1.048.576 token, riêng 13 lớp global cần 13 GiB FP16 hoặc 4,0625 GiB Q4 (20 byte/32 giá trị). Đây là dự toán payload. Khả năng chạy còn phụ thuộc workspace, băng thông và chất lượng.

## Drafter tùy chọn

[Assistant 1966a87](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/blob/1966a87abdb368b106ae19d1382667ecf6d0b928/packed_quant_config.json) có 36 ma trận W4, 45 tensor BF16, activation và KV BF16. Đóng gói riêng. [Config DFlash-2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/blob/1966a87abdb368b106ae19d1382667ecf6d0b928/config.json) dùng block 16, tap 1/13/25/37/49 và selector top-16. Đo riêng tác động của block 8, FP16 và A8. Giữ đường autoregressive độc lập.
