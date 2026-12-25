# P1 · Converter và chuẩn CPU

[Bảng tiến độ](README.md) · [Kiến trúc](../ARCHITECTURE.md) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Đảo được toàn bộ artifact và có fixture kiểm từng lớp. Chỉ đổi layout, giữ nguyên bit trọng số QAT.

## P1-01

**Đọc Safetensors theo hàng**

Phụ thuộc: P0-02

- [x] Từ manifest, ánh xạ 418 bộ packed/scale/offset và 209 norm theo tên đầy đủ. Kiểm shape từng lớp.
- [x] Đọc streaming theo khoảng byte, tính từ cuối header. Kiểm hàng đầu, cuối và biên shard với reader độc lập.
- [x] Từ chối tên thiếu/trùng, tensor thừa, sai dtype, offset chồng lấn, tràn và vượt file trước khi đọc payload.

Bằng chứng: 25/12/2026 · CPU, revision a40eef9 · tools.audit_reader kiểm 2.926 hàng và biên ba shard với mmap và safetensors 0.8.0. tests.test_checkpoint kiểm cấu trúc sai trước khi đọc payload.

## P1-02

**Giải mã Q4 gốc**

Phụ thuộc: P0-01

- [x] Tách cột chẵn/lẻ từ byte packed và tính dense tham chiếu trên mẫu thật.
- [x] Tạo hàm chuẩn độc lập giải mã từng nhóm 256 bằng FP32 rồi cast BF16 theo Meta.
- [x] So bit BF16 với chuẩn Meta trên mã 0–15, offset phân số, scale nhỏ và biên hai nhóm. Tách sai lệch trước và sau cast.

Bằng chứng: 25/12/2026 · CPU, revision a40eef9 · tools.audit_decode so PyTorch 2.11.0 theo packed_quant_config.json, khớp từng bit trên 256 byte tổng hợp và hàng cuối của 418 ma trận. L2 mẫu trước cast bằng 0, sau cast 0,001708.

## P1-03

**A8 theo token**

Phụ thuộc: P0-01

- [x] Tính một scale FP16 trên toàn K cho mỗi hàng, RTNE rồi chặn [-127,127].
- [x] Kiểm zero, tie hai dấu, subnormal, clipping và NaN bằng `python -m unittest tests.test_quant`.
- [x] Xuất tổng INT32 mỗi 256 mã. So bit scale, mã và tổng với chuẩn độc lập trên K=4096/6656/19968, nhiều token và scale tràn.

Bằng chứng: 24/12/2026 · tests.test_quant so bit scale, mã và tổng INT32 với vòng lặp scalar tại K 4096/6656/19968, gồm tràn FP16.

## P1-04

**Projection W4A8**

Phụ thuộc: P1-01, P1-02, P1-03

- [x] Tích lũy dot INT32, hiệu chỉnh offset theo nhóm và nhân sx cho output FP32.
- [x] So dense FP64 với cùng A8 trên 2 nhóm tổng hợp và mẫu gate thật.
- [x] Kiểm dot, tổng và sai số đầu ra từng shape của target bằng các hàng thật sau khi reader sẵn sàng. Thử metadata sai shape, NaN và nhóm cuối.

Bằng chứng: 25/12/2026 · CPU, revision a40eef9 · tools.audit_reader so từng dot và tổng với INT64, 12 mẫu đầu/cuối của 6 shape, L2 tương đối tối đa 1,85 × 10⁻⁷ so với FP64. tests.test_quant kiểm metadata lỗi và nhóm cuối.

## P1-05

**Đảo layout nibble**

Phụ thuộc: P0-01

- [x] Ghép q0/q4 đến q3/q7, kiểm vector mẫu và chiều K sai.
- [x] Đảo lại đúng mọi mã trên 64 hàng thật.
- [x] Tạo inverse dùng lại được. Thử đủ 256 giá trị byte, hàng cuối, tile lẻ và các K hợp lệ. So nguyên byte packed, scale và offset trước/sau.

Bằng chứng: 24/12/2026 · tests.test_quant và tests.test_rows đảo byte và bit metadata trên CPU, đủ 256 giá trị byte. tools.check_meta --all-shapes qua trên mẫu a40eef9.

## P1-06

**Gộp tensor theo hàng**

Phụ thuộc: P1-01, P1-05

- [x] Tạo mapping Q/K/V/gate → 8704 hàng, gate/up → 39936 hàng. Hỗ trợ hai vùng riêng và xen cặp.
- [x] Áp cùng hoán vị cho mã, scale, offset. Giữ Q/K half-split và embedding tách LM head.
- [x] Đảo từng biến thể trên 52 lớp, kiểm từng byte và dùng mẫu đánh số hàng để bắt lỗi đảo nhánh.

Bằng chứng: 25/12/2026 · CPU, revision a40eef9 · tools.audit_rows đảo đúng byte cả split và paired trên 52 lớp thật. tests.test_rows kiểm đánh số hàng, thứ tự nhánh và bit metadata.

## P1-07

**Writer và loader .mi50**

Phụ thuộc: P1-06

- [x] Định nghĩa version thử nghiệm, directory little-endian, layout ID, revision, checksum, shape và các vùng căn chỉnh.
- [x] Ghi streaming, nạp lại và so bit đủ 418 ma trận, 209 norm với nguồn qua inverse. Báo dung lượng và peak RAM.
- [x] Thử sai magic, version, checksum, layout, padding, tràn số, overlap và file thiếu byte. Loader phải từ chối trước upload.

Bằng chứng: 25/12/2026 · CPU, revision a40eef9 · tools.convert .local/target .local/glimmer-target.mi50 kiểm ngược từng byte sau khi nạp lại. Kết quả `verified 418 matrices and 209 norms, bytes=14364768256 peak_rss_kib=276692`. tests.test_container và tests.test_convert kiểm file lỗi, thứ tự hàng và metadata. Layout 1 thử nghiệm, chưa upload GPU.

## P1-08

**Fixture và trace 52 lớp**

Phụ thuộc: P0-03, P1-01, P1-04, P1-07

- [x] Tách graph tham chiếu Meta và graph số học nhóm. Ghi mode, revision, ID và hash nguồn.
- [x] So FFN, Q/K, KV, residual từng block 0–3 rồi trace 48, 51 và logits cuối. Ghi sai số từng điểm trước fusion.
- [x] Xuất blocks.npz và head theo BUILD. Chạy tools.score với cùng ID, kiểm NLL, top-1/5, cosine, PPL, vị trí lệch và lỗi khác chuỗi.

Bằng chứng: 25/12/2026 · CPU i5-12400F, GCC 13.3 Release, OpenMP 6 luồng, NumPy 1.26.4, revision a40eef9. [Lệnh tái tạo](../BUILD.md#trace-cpu-52-lớp) dùng tools.reference, tools.score và tools.trace. [Kết quả theo từng điểm và ID](../results/p1-trace.json) có 49 điểm mỗi mẫu và toàn bộ logits. tests.test_score và tests.test_trace từ chối hai chuỗi ID khác nhau. tests.test_reference đối chiếu helper C++ với NumPy cho cả hai mode.

| Mẫu | Nhãn | Top-1 trùng | Giao top-5 | Cosine trung bình | PPL meta → grouped |
|---|---:|---:|---:|---:|---:|
| Tiếng Việt | 9 | 9/9 | 91,11% | 0,99381 | 26,58 → 29,17 |
| Python | 10 | 10/10 | 88,00% | 0,98498 | 10,72 → 10,70 |
| Đoạn gọi công cụ | 45 | 42/45 | 82,22% | 0,99558 | 3,82 → 4,10 |

Vị trí nhãn lệch đầu tiên của đoạn gọi công cụ là 4. Hàng cuối không có nhãn của mẫu tiếng Việt dự đoán ID 25794 và 51986. Ba mẫu ngắn dùng để phát hiện sai lệch giữa hai cách tính. Chưa có kết luận về chất lượng trên tập đánh giá độc lập.

**Kiểm tra chéo sau P1-08**

25/12/2026 · CPU · [Lệnh kiểm](../BUILD.md#tách-lỗi-convert-và-sai-lệch-số-học) · [Kết quả](../results/p1-conversion-audit.json)


Hai trace P1-08 ban đầu đều đọc Safetensors. Reader độc lập với phép gộp hàng và đổi nibble của converter đã đối chiếu đủ 14.364.686.336 byte payload. Với mẫu tiếng Việt, mỗi nhánh chạy lại từ .mi50 khớp từng byte tại 49 điểm và 2.020.480 logits so với chính nhánh đó từ nguồn.

Khi cố định A8, trung vị L2 tương đối giữa hai phép chiếu là 0,001098. Sau khi trừ phần do làm tròn trọng số BF16, phần dư lớn nhất là 2,06 × 10⁻⁷. Đầu vào O ở block 0 lệch 0,196% trước A8 và 1,149% sau A8. Có 418/40.960 mã INT8 đổi giá trị.

Giữ nguyên mã QAT, scale, offset và layout. Đánh giá riêng ảnh hưởng của việc bỏ làm tròn BF16 trước khi chọn đường tính mặc định. Chưa đối chiếu với toàn bộ runtime chính thức của Meta.

**Đối chứng BF16 bằng bảng tra**

25/12/2026 · CPU a40eef9 · [Kết quả chi tiết](../results/p1-bf16-lut.json) · [Tái tạo](../BUILD.md#giữ-bước-làm-tròn-bf16-bằng-bảng-tra)

Bảng tra 16 mức khớp từng byte với fixture meta đã lưu trên cả ba mẫu, tổng 147 điểm trace và 13.537.216 logits, gồm cả vị trí cuối. NLL và PPL giữ nguyên. Đọc lại từ .mi50 trên CPU cũng khớp đủ 49 điểm và 2.020.480 logits tiếng Việt.

| Số token | Meta | Grouped | BF16 LUT |
|---|---:|---:|---:|
| 1 | 14,73 ms | 8,52 ms | 25,10 ms |
| 10 | 56,52 ms | 40,00 ms | 66,73 ms |

Tổng p50 sáu lát trên i5-12400F, 6 luồng, 3 lượt làm nóng và 21 lượt đo. Giữ meta làm chuẩn chính xác, grouped để đo đánh đổi và bf16_lut làm phương án đối chiếu cho kernel sau này. Chưa chọn kernel mặc định cho MI50.
