# ADR-0003: Định dạng Container `.mi50` v2 lưu sẵn Tile 128 hàng với tương thích lùi v1

**Trạng thái:** Đề xuất (`2026-12-27`) · Nghiệm thu tại [P12-02](../tickets/P12-gemm-occupancy-and-container-v2.md#p12-02)

## Bối cảnh

Khi khởi động `MuseEngine` trên định dạng `.mi50` v1 hiện tại:
1. `Container` mở lại tệp `std::ifstream` 629 lần cho từng tensor riêng lẻ; kể cả sau khi tối ưu pinned double-buffer ở Đợt 7 ([mi50-round7-load.json](../results/mi50-round7-load.json)), đọc nguội từ NVMe vẫn mất `9,31 s` (ấm `3,82 s`).
2. Sau khi tải xong lên VRAM, `MuseEngine` chạy `repack_projection` ([engine.hpp](../../src/engine.hpp)) cho 208 ma trận và `lm_head` đã đệm (`202.112` hàng) để hoán vị hàng sang `weight_group<128>`. **Số đo phân rã thực tế (`bench_load.py --breakdown`, warm, `v1`, `14,36 GB` / `420` tensor):**
   - Tắt `--verify-sha` (`3.641,67 ms`): `read_ms = 2.703,91 ms` (**74,2%**, `5,31 GB/s`), `h2d_ms = 193,75 ms`, **`repack_ms = 81,74 ms` (2,2%)**, `open_ms = 6,64 ms`, `norms_ms = 6,26 ms`, `verify_rb_ms = 7,01 ms`.
   - Bật `--verify-sha` (`84.961,25 ms`): **`sha256_ms = 81.670,11 ms` (96,1%, `0,18 GB/s` đơn luồng)**, `read_ms = 2.503,05 ms`, `repack_ms = 80,09 ms` (**0,09%**).
3. `lm_head` (`[202048, 6656]`) đã được đệm `202.112` hàng và repack trong VRAM ở `P8-02` (đạt `99,54%` VALU). 36 ma trận W4 của drafter DFlash-2 (`.local/glimmer-assistant.mi50`) vẫn chưa được repack.

## Quyết định

1. **Đo phân rã khởi động trước khi chốt `.mi50` v2**: Bắt buộc chạy `python3 tools/bench_load.py --breakdown` (tách `open_ms`, `read_ms`, `sha256_ms`, `h2d_ms`, `norms_ms`, `verify_rb_ms`, `repack_ms`) trên tệp `v1` trước khi chuyển trạng thái ADR này sang `Đã chấp nhận`.
2. **Tách độc lập `P12-04` lên `v1` trước (`1 FD + pread đa luồng + SHA-256 song song`)**: Thay `std::ifstream` theo từng tensor trong `weight_upload.hpp` bằng 1 file descriptor POSIX dùng chung, 4 luồng đọc `pread()` song song vào 4 bộ đệm pinned `32 MiB`, song song hóa SHA-256 khi bật `--verify-sha`, và chỉ bật `O_DIRECT` theo block căn `4096 B` (tránh `EINVAL` ở tensor không chia hết `4096`).
3. **Định nghĩa phiên bản container `.mi50` v2 (khi có bằng chứng cần lưu sẵn cho assistant/target)**: Lưu trực tiếp trên đĩa bố cục `weight_group<128>` cho 4 phép chiếu target, `lm_head` đệm `202.112` hàng, và toàn bộ ma trận W4 của assistant DFlash-2 (`qkv` gộp `[6144, 6656]`). Giữ tương thích lùi 100% với `.mi50` v1 (khi nạp v1 vẫn chạy `repack_projection` trên GPU).
4. **Kiểm toán đảo ngược bit-exact với Meta Safetensors**: `tools/audit_artifact.py` đảo ngược từng nhóm `weight_group<128>` trong tệp v2 về thứ tự row-major gốc (loại 64 hàng đệm ở `lm_head`) và đối chiếu từng byte + SHA-256 với 3 shard nguồn `a40eef9` / assistant `1966a87`.

## Các phương án đã cân nhắc

- **Bỏ hỗ trợ định dạng `.mi50` v1**: Buộc người dùng convert lại toàn bộ file `14,4 GB` trước khi chạy bản mới, vi phạm tính ổn định của bộ test và dữ liệu `.local/` hiện hữu. Loại.
- **Tạo tệp cache `.repacked` ẩn bên cạnh file v1**: Nhân đôi dung lượng đĩa chiếm dụng thêm `~14,4 GB` trên NVMe và làm phức tạp chuỗi kiểm chứng SHA-256 nguồn. Loại.

## Hệ quả

- **Cập nhật sau `P12-04` (27/12/2026)**: Sau khi triển khai `1 FD + pread` song song + OpenSSL `EVP_sha256()` + `--direct-io` ngay trên `v1` ([p12-04-load-mi50.json](../results/p12-04-load-mi50.json)):
  - `warm_sha`: **`84,96 s -> 6,76 s` (12,6×)**, `sha256_ms: 81,67 -> 5,24 s` (`2,74 GB/s`, **15,6×**).
  - `warm_no_sha`: **`3,64 s -> 2,72 s`** (`open_ms: 6,64 -> 0,02 ms`, `read_ms: 2,70 -> 1,25 s` @ `11,52 GB/s`, `repack_ms = 82,26 ms`).
  - `cold_direct_io`: **`9,93 s`** (`read_ms = 8,69 s` @ **`1,65 GB/s`** — đạt **92%** trần `dd iflag=direct` đo trực tiếp trên `/mnt/skhynix` là `1,80 GB/s`), nhanh hơn `cold_buffered` (`10,76 s`).
  - Do `repack_ms` chỉ chiếm `~82 ms` (`~0,8%` cold / `3,0%` warm) và mục tiêu cũ `cold <= 5,2 s` / `warm <= 1,5 s` vượt trần vật lý NVMe + PCIe Gen3, **ADR-0003 v2 tiếp tục giữ trạng thái `Đề xuất` (tạm hoãn)** cho tới khi `P10-02` repack W4A16 của assistant cần lưu sẵn layout mới trên đĩa.
- **Tích cực**: Tách rõ và giải quyết đúng nút thắt thật sự (`open`/`read`/SHA-256) qua `P12-04` ngay trên `v1`; khi áp dụng v2 sẽ bỏ hẳn bước repack GPU (`~82 ms` ở target) và giữ sẵn layout tối ưu cho drafter W4A16.
- **Tiêu cực / Đánh đổi**: Công cụ convert (`tools/convert.py`, `tools/convert_assistant.py`) và `tests/container.cpp` phải duy trì kiểm thử cho cả hai nhánh v1 và v2.
- **Rủi ro & Giảm thiểu**: Rủi ro sai hoán vị khi đóng gói ngoại tuyến được chặn tuyệt đối bằng bước tự kiểm đảo ngược và so SHA-256 trong `convert.py` + `audit_artifact.py` trước khi công bố file `.mi50` v2.
