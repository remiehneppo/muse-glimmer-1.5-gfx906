# P0 · Nguồn và thiết bị

[Bảng tiến độ](README.md) · [Kiến trúc](../ARCHITECTURE.md) · [Kiểm thử](../BUILD.md)

**Điều kiện kết thúc** — Xác minh độc lập nguồn text và MI50. P1 có thể bắt đầu trên CPU khi chờ card.

## P0-01

**Mẫu QAT từ Meta**

Phụ thuộc: —

- [x] Đọc header shard 1–3 đúng revision, đếm 1463 tensor và kiểm dtype, shape của 418 bộ W4.
- [x] Đảo interleave của 64 hàng gate lớp 0, khớp 425984 mã.
- [x] Chạy `python -m tools.check_meta` với 8 vector seed 906, L2 tương đối so với FP64 cùng A8 dưới 1e-5.

Bằng chứng: 24/12/2026 · [check_meta](../../tools/check_meta.py) đạt 1,05 × 10⁻⁷ trên mẫu. Chưa kiểm toàn payload.

## P0-02

**Manifest checkpoint text**

Phụ thuộc: P0-01

- [x] Đọc index, config, generation config và hai đặc tả quant từ revision target đã ghim. Tách vision khỏi text.
- [x] Lập manifest tên, shard, byte, SHA256 từ nguồn tin cậy và revision từng file.
- [x] Hash đủ ba shard cục bộ. Thử thiếu shard, file cắt ngắn, sai hash và trộn revision. Chỉ xuất manifest đã xác minh nếu mọi file khớp.

Bằng chứng: 25/12/2026 · CPU, revision a40eef9 · tools.fetch_target và tools.checkpoint xác minh SHA256 11 file, gồm đủ ba shard text. Manifest .local/verified.json khớp tools/target.json. tests.test_checkpoint kiểm thiếu, cắt ngắn, sai hash và trộn file.

## P0-03

**Tokenizer và hội thoại**

Phụ thuộc: P0-02

- [x] Ghim tokenizer, cấu hình và chat template vào manifest. Đối chiếu vocab 202048 và ID đặc biệt.
- [x] Lưu cặp text và ID cho tiếng Việt, code, nhiều lượt và tool call với tham số template cố định.
- [x] So từng ID với tokenizer Meta, kiểm BOS không lặp và EOS/EOT đúng vị trí. Từ chối template sai revision.

Bằng chứng: 25/12/2026 · CPU, revision a40eef9 · tools.check_tokenizer khớp toàn bộ 160/160/172/220 ID với fixture AutoTokenizer, vocab 202048, BOS duy nhất và EOT cuối. Thử sửa một byte template cùng kích thước bị từ chối.

## P0-04

**Build và kiểm ISA**

Phụ thuộc: —

- [x] Build Release CPU và chạy CTest trong build-native.
- [x] Cross-compile muse-probe theo BUILD với ROCm cho gfx906.
- [x] Chạy `tools/check-isa.sh build-native-hip/isa`, kiểm ELF, Wave64, dot4 và dot2.

Bằng chứng: 24/12/2026 · [Probe](../../src/probe.hip.cpp) và [kiểm ISA](../../tools/check-isa.sh) qua trên ROCm 7.14.0-3, 6 kernel Wave64. Chỉ xác minh biên dịch.

## P0-05

**Probe runtime MI50**

Phụ thuộc: P0-04

- [x] Ghi driver, stack, PCI, VRAM, 60 CU, Wave64 và gfx906. Bỏ override trước khi chạy.
- [x] Chạy `build-native-hip/muse-probe`, kiểm add, dot có dấu, chuỗi dot và checksum đọc HBM.
- [x] Lưu lệnh, log, mã thoát 0, thời gian launch, copy và đọc 1 GiB. Loại kết quả nếu probe dừng giữa chừng.

Bằng chứng: 26/12/2026 · MI50 32 GiB (`0x1002:0x66a0`, subsystem `0x1002:0x081e`, `gfx906:sramecc+:xnack-`, 60 CU, Wave64, VRAM 34.342.961.152 B, PCI `0000:05:00.0`), driver `6.8.0-149-generic`, ROCm/HIP `7.14.60850-1b2a555677`, Clang `23.0.0git` · [Log probe](../results/p0-probe-mi50.txt) hai lượt liên tiếp mã thoát 0 (`add65537 dot4 dot2 PASS`): lượt 1 `dot4_us=5.4704`, `dot2_us=5.0288`, `empty_us=1.4576`, `copy_GB_s=795.081`, `read_GB_s=770.496`; lượt 2 `dot4_us=5.4176`, `dot2_us=4.904`, `empty_us=1.4544`, `copy_GB_s=762.732`, `read_GB_s=770.775`. Sửa [device.hpp](../../src/device.hpp) chấp nhận PCI ID `0x66a0` ngoài chuỗi `MI50` do ROCm trả tên chung `AMD Radeon Graphics`.
