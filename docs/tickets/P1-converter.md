# P1 · Converter và chuẩn CPU

[Bảng tiến độ](README.md) · [Kiến trúc](../ARCHITECTURE.md) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Đảo được toàn bộ artifact và có fixture kiểm từng lớp. Chỉ đổi layout, giữ nguyên bit trọng số QAT.

## P1-01

**Đọc Safetensors theo hàng**

Phụ thuộc: P0-02

- [ ] Từ manifest, ánh xạ 418 bộ packed/scale/offset và 209 norm theo tên đầy đủ. Kiểm shape từng lớp.
- [ ] Đọc streaming theo khoảng byte, tính từ cuối header. Kiểm hàng đầu, cuối và biên shard với reader độc lập.
- [ ] Từ chối tên thiếu/trùng, tensor thừa, sai dtype, offset chồng lấn, tràn và vượt file trước khi đọc payload.

## P1-02

**Giải mã Q4 gốc**

Phụ thuộc: P0-01

- [x] Tách cột chẵn/lẻ từ byte packed và tính dense tham chiếu trên mẫu thật.
- [ ] Tạo hàm chuẩn độc lập giải mã từng nhóm 256 bằng FP32 rồi cast BF16 theo Meta.
- [ ] So bit BF16 với chuẩn Meta trên mã 0–15, offset phân số, scale nhỏ và biên hai nhóm. Tách sai lệch trước và sau cast.

Bằng chứng: 24/12/2026 · [check_meta](../../tools/check_meta.py) có đường dense FP64 cho mẫu gate, chưa có chuẩn cast BF16.

## P1-03

**A8 theo token**

Phụ thuộc: P0-01

- [x] Tính một scale FP16 trên toàn K cho mỗi hàng, RTNE rồi chặn [-127,127].
- [x] Kiểm zero, tie hai dấu, subnormal, clipping và NaN bằng `python -m unittest tests.test_quant`.
- [ ] Xuất tổng INT32 mỗi 256 mã. So bit scale, mã và tổng với chuẩn độc lập trên K=4096/6656/19968, nhiều token và scale tràn.

Bằng chứng: 24/12/2026 · [activation](../../tools/quant.py) và [test](../../tests/test_quant.py) qua trên CPU. Tổng hiện tính bên trong projection.

## P1-04

**Projection W4A8**

Phụ thuộc: P1-01, P1-02, P1-03

- [x] Tích lũy dot INT32, hiệu chỉnh offset theo nhóm và nhân sx cho output FP32.
- [x] So dense FP64 với cùng A8 trên 2 nhóm tổng hợp và mẫu gate thật.
- [ ] Kiểm dot, tổng và sai số đầu ra từng shape của target bằng các hàng thật sau khi reader sẵn sàng. Thử metadata sai shape, NaN và nhóm cuối.

Bằng chứng: 24/12/2026 · [project](../../tools/quant.py) qua test_projection_against_dense và mẫu P0-01.

## P1-05

**Đảo layout nibble**

Phụ thuộc: P0-01

- [x] Ghép q0/q4 đến q3/q7, kiểm vector mẫu và chiều K sai.
- [x] Đảo lại đúng mọi mã trên 64 hàng thật.
- [ ] Tạo inverse dùng lại được. Thử đủ 256 giá trị byte, hàng cuối, tile lẻ và các K hợp lệ. So nguyên byte packed, scale và offset trước/sau.

Bằng chứng: 24/12/2026 · [test_nibbles](../../tests/test_quant.py) và P0-01 qua. Inverse mới nằm trong phép kiểm mẫu.

## P1-06

**Gộp tensor theo hàng**

Phụ thuộc: P1-01, P1-05

- [ ] Tạo mapping Q/K/V/gate → 8704 hàng, gate/up → 39936 hàng. Hỗ trợ hai vùng riêng và xen cặp.
- [ ] Áp cùng hoán vị cho mã, scale, offset. Giữ Q/K half-split và embedding tách LM head.
- [ ] Đảo từng biến thể trên 52 lớp, kiểm từng byte và dùng mẫu đánh số hàng để bắt lỗi đảo nhánh.

## P1-07

**Writer và loader .mi50**

Phụ thuộc: P1-06

- [ ] Định nghĩa version thử nghiệm, directory little-endian, layout ID, revision, checksum, shape và các vùng căn chỉnh.
- [ ] Ghi streaming, nạp lại và so bit đủ 418 ma trận, 209 norm với nguồn qua inverse. Báo dung lượng và peak RAM.
- [ ] Thử sai magic, version, checksum, layout, padding, tràn số, overlap và file thiếu byte. Loader phải từ chối trước upload.

## P1-08

**Fixture và trace 52 lớp**

Phụ thuộc: P0-03, P1-01, P1-04, P1-07

- [ ] Tách graph tham chiếu Meta và graph số học nhóm. Ghi mode, revision, ID và hash nguồn.
- [ ] So FFN, Q/K, KV, residual từng block 0–3 rồi trace 48, 51 và logits cuối. Ghi sai số từng điểm trước fusion.
- [ ] Xuất blocks.npz và head theo BUILD. Chạy tools.score với cùng ID, kiểm NLL, top-1/5, cosine, PPL, vị trí lệch và lỗi khác chuỗi.
