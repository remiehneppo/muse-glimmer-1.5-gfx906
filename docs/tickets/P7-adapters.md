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

- [ ] Nạp một adapter cho target, mặc định tắt. Kiểm prefill và decode với CPU trước khi đo. Theo dõi vùng đệm, VRAM và số launch tăng thêm.
- [ ] Đưa danh tính adapter và hệ số hiệu dụng vào khóa cache. Khi đổi cấu hình, loại KV và prefix không tương thích, chạy lại prompt và so với phiên mới.
- [ ] Kiểm chuyển giữa hai adapter, về trạng thái tắt và nạp lỗi. Không áp thay đổi lên DFlash-2.

## P7-05

**Đánh giá chất lượng và hiệu năng trên MI50**

Phụ thuộc: P7-04, P3b-05

- [ ] Chạy 12 cấu hình cùng dữ liệu, seed và stack theo kế hoạch. Báo logits, KL, PPL, khả năng làm theo yêu cầu, chất lượng tiếng Việt, code và tool.
- [ ] Đo thời gian nạp, TTFT, prefill, decode, VRAM đỉnh và context còn dùng được. Tách chi phí đổi adapter khỏi phiên ổn định.
- [ ] Công bố kết quả từng adapter và từng nhánh so với Meta gốc. Chỉ xem xét merge cố định sau đánh giá riêng về sai số lượng tử hóa lại.
